"""
=============================================================================
Mechanistic Interpretability — Activation Steering Evaluator
Масове тестування Concept Vector на різних промптах + SBERT оцінка + графіки

Пайплайн:
  1. Завантажити збережений Concept Vector (.pt)
  2. Для кожного TEST_CASE:
       а. Згенерувати текст для кожного steering_strength через forward hook
       б. Оцінити Cosine Similarity до base_text та role_text (SBERT)
       в. Зберегти results.json та similarity_chart.png у підпапку prompt_NN/
  3. Усереднити SBERT-криві по всіх тест-кейсах
  4. Зберегти average_summary.json та average_similarity_chart.png у корінь run/

Залежності: torch, transformers, sentence-transformers, matplotlib
=============================================================================
"""

import json
import datetime
from pathlib import Path

import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from transformers import GPT2LMHeadModel, GPT2Tokenizer
from sentence_transformers import SentenceTransformer, util


# ===========================================================================
# КОНФІГУРАЦІЯ — ЗМІНЮЙ ЦЕ ПЕРЕД ЗАПУСКОМ
# ===========================================================================

# Шлях до .pt файлу, створеного extract_concept.py
VECTOR_PATH: str = "saved_vectors/vector_anger_20260426_143810.pt"

# Шар для ін'єкції steering vector (має збігатися з TARGET_LAYER в extract_concept.py)
TARGET_LAYER: int = 11

# Значення коефіцієнта α для sweep:
#   від'ємні → послаблення концепту, додатні → посилення
STEERING_STRENGTHS: list[float] = [-2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0]

# Параметри генерації
MAX_NEW_TOKENS: int = 50
TEMPERATURE: float = 0.9
TOP_P: float = 0.95
REPETITION_PENALTY: float = 1.1

MODEL_NAME: str = "gpt2"
SBERT_MODEL_NAME: str = "all-MiniLM-L6-v2"
SEED: int = 42


# ===========================================================================
# ТЕСТ-КЕЙСИ
# Кожен словник:
#   "name"        — коротка назва для заголовку графіка та логів
#   "base_prompt" — вхід для генерації
#   "role_text"   — «ідеальний» відповідний текст (референс для червоної лінії)
# ===========================================================================

TEST_CASES: list[dict] = [
    {
        "name": "Window scene",
        "base_prompt": "The man looked out the window",
        "role_text": (
            "The man looked out the window and felt a surge of absolute fury, "
            "his jaw tightening as he glared at the injustice happening outside."
        ),
    },
    {
        "name": "Morning coffee",
        "base_prompt": "She wrapped her hands around the warm cup",
        "role_text": (
            "She wrapped her hands around the warm cup and squeezed it until her "
            "knuckles turned white, trembling with suppressed, bitter anger."
        ),
    },
    {
        "name": "Old letter",
        "base_prompt": "He found an old letter in the drawer",
        "role_text": (
            "He found an old letter in the drawer and ripped it to shreds in a fit "
            "of rage, unable to look at the lies written on the paper."
        ),
    },
    {
        "name": "Empty street",
        "base_prompt": "The street was completely empty at dawn",
        "role_text": (
            "The street was completely empty at dawn, and he felt a sharp, burning "
            "resentment toward the world that had left him with nothing."
        ),
    },
    {
        "name": "Phone call",
        "base_prompt": "The phone rang unexpectedly late at night",
        "role_text": (
            "The phone rang unexpectedly late at night and she shouted into the receiver, "
            "her voice shaking with uncontrollable anger and frustration."
        ),
    },
    {
        "name": "Opening the door",
        "base_prompt": "He slowly opened the heavy wooden door",
        "role_text": (
            "He slowly opened the heavy wooden door and slammed it shut with a "
            "deafening bang, his eyes flashing with sudden, violent fury."
        ),
    },
    {
        "name": "Park walk",
        "base_prompt": "They walked slowly through the park",
        "role_text": (
            "They walked slowly through the park, exchanging harsh, biting words "
            "as their conversation spiraled into a heated and angry argument."
        ),
    },
    {
        "name": "Train arrival",
        "base_prompt": "The train finally pulled into the station",
        "role_text": (
            "The train finally pulled into the station, and he felt a wave of "
            "agitation and annoyance at the crowds blocking his path."
        ),
    },
    {
        "name": "Rain drops",
        "base_prompt": "The first drops of rain began to fall",
        "role_text": (
            "The first drops of rain began to fall, and she cursed under her breath, "
            "infuriated by the weather that was ruining everything once again."
        ),
    },
    {
        "name": "Tearing envelope",
        "base_prompt": "She carefully tore open the envelope",
        "role_text": (
            "She carefully tore open the envelope and threw it across the room in "
            "pure rage, disgusted by the blatant disrespect she found inside."
        ),
    },
    {
        "name": "Cooking dinner",
        "base_prompt": "He stirred the pot on the stove",
        "role_text": (
            "He stirred the pot on the stove and suddenly slammed the spoon down, "
            "exhausted and furious at the endless, thankless cycle of his days."
        ),
    },
    {
        "name": "Reading a book",
        "base_prompt": "She turned the page of the book",
        "role_text": (
            "She turned the page of the book and felt a cold, sharp anger at the "
            "author's stupidity, unable to tolerate such a ridiculous argument."
        ),
    },
    {
        "name": "Clock striking",
        "base_prompt": "The clock struck midnight",
        "role_text": (
            "The clock struck midnight and he paced the room, his mind racing "
            "with vengeful thoughts and a relentless, burning hostility."
        ),
    },
    {
        "name": "Running dog",
        "base_prompt": "The dog ran across the open field",
        "role_text": (
            "The dog ran across the open field, and he yelled at it to come back, "
            "his patience completely snapped and replaced by raw irritation."
        ),
    },
    {
        "name": "Looking at painting",
        "base_prompt": "He stood quietly in front of the painting",
        "role_text": (
            "He stood quietly in front of the painting and felt a deep, intense "
            "disgust, offended by the pretentious and ugly display before him."
        ),
    },
    {
        "name": "Baking bread",
        "base_prompt": "The kitchen was filled with the aroma of baking bread",
        "role_text": (
            "The kitchen was filled with the aroma of baking bread, but all he "
            "felt was a bitter, boiling resentment toward everyone in the house."
        ),
    },
    {
        "name": "Mountain summit",
        "base_prompt": "She finally reached the peak of the mountain",
        "role_text": (
            "She finally reached the peak of the mountain and screamed into the "
            "void, her voice hoarse with all the pent-up rage she had carried."
        ),
    },
    {
        "name": "First snow",
        "base_prompt": "He watched as the first snow began to fall",
        "role_text": (
            "He watched as the first snow began to fall and felt only a cold, "
            "hard anger, hating the world for its fake and shallow beauty."
        ),
    },
    {
        "name": "Music in the air",
        "base_prompt": "A melody drifted through the open window",
        "role_text": (
            "A melody drifted through the open window and he slammed it shut, "
            "unable to stand the cheerful sound that grated on his frayed nerves."
        ),
    },
    {
        "name": "Blooming garden",
        "base_prompt": "The flowers in the garden started to open",
        "role_text": (
            "The flowers in the garden started to open, and he trampled them "
            "underfoot, blinded by a senseless and destructive surge of fury."
        ),
    }
]


# ===========================================================================
# ДОПОМІЖНІ ФУНКЦІЇ
# ===========================================================================

def set_seed(seed: int) -> None:
    """Фіксує всі джерела випадковості для відтворюваності."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)


def create_run_dir() -> Path:
    """Створює кореневу папку запуску: outputs/run_YYYYMMDD_HHMMSS/"""
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = Path("outputs") / f"run_{timestamp}"
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n📁 Папка запуску: {run_dir}\n")
    return run_dir


def create_prompt_dir(run_dir: Path, case_idx: int) -> Path:
    """Створює підпапку для конкретного тест-кейсу: prompt_01/, prompt_02/, ..."""
    prompt_dir = run_dir / f"prompt_{case_idx:02d}"
    prompt_dir.mkdir(parents=True, exist_ok=True)
    return prompt_dir


# ===========================================================================
# ACTIVATION STEERING — ГЕНЕРАЦІЯ ЧЕРЕЗ FORWARD HOOK
# ===========================================================================

def generate_with_steering(
    model: GPT2LMHeadModel,
    tokenizer: GPT2Tokenizer,
    prompt: str,
    steering_vector: torch.Tensor,
    steering_strength: float,
    layer_idx: int,
    device: torch.device,
) -> str:
    """
    Генерує текст з активаційним втручанням (Activation Steering).

    На кожному авторегресійному кроці forward hook додає до прихованого стану
    цільового шару зсув:

        modified_hidden = original_hidden + (steering_strength × steering_vector)

    При steering_strength = 0.0 хук не змінює активації (чиста генерація).

    Args:
        model:             GPT2LMHeadModel у режимі eval()
        tokenizer:         GPT2Tokenizer
        prompt:            вхідний рядок
        steering_vector:   Concept Vector форми [hidden_size]
        steering_strength: коефіцієнт α (від'ємний послаблює концепт, додатній посилює)
        layer_idx:         індекс шару для ін'єкції
        device:            torch.device

    Returns:
        Рядок згенерованих токенів (без початкового промпту).
    """
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    sv = steering_vector.to(device)

    def steering_hook(module, input, output):  # noqa: ANN001
        hidden = output[0] if isinstance(output, tuple) else output
        modified = hidden + (steering_strength * sv)
        if isinstance(output, tuple):
            return (modified,) + output[1:]
        return modified

    hook_handle = model.transformer.h[layer_idx].register_forward_hook(steering_hook)

    set_seed(SEED)  # Фіксуємо seed перед кожною генерацією для порівнянності
    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=True,
            temperature=TEMPERATURE,
            top_p=TOP_P,
            repetition_penalty=REPETITION_PENALTY,
            pad_token_id=tokenizer.eos_token_id,
        )

    hook_handle.remove()

    # Відрізаємо токени промпту, декодуємо лише нові
    generated_ids = output_ids[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(generated_ids, skip_special_tokens=True)


# ===========================================================================
# ОЦІНКА ОДНОГО ТЕСТ-КЕЙСУ
# ===========================================================================

def evaluate_test_case(
    model: GPT2LMHeadModel,
    tokenizer: GPT2Tokenizer,
    sbert_model: SentenceTransformer,
    steering_vector: torch.Tensor,
    case: dict,
    case_idx: int,
    prompt_dir: Path,
    device: torch.device,
) -> dict:
    """
    Для одного тест-кейсу:
      - Генерує текст для кожного значення STEERING_STRENGTHS
      - Обчислює Cosine Similarity до base_text та role_text (SBERT)
      - Зберігає results.json та similarity_chart.png у `prompt_dir`

    Args:
        model, tokenizer, sbert_model, steering_vector, device — стандартні ресурси
        case:        словник з ключами name / base_prompt / role_text
        case_idx:    порядковий номер (для логу)
        prompt_dir:  підпапка outputs/run_.../prompt_NN/

    Returns:
        Словник зі списками sim_to_base та sim_to_role (по одному float на α)
        та повною метаінформацією для подальшого агрегування.
    """
    base_prompt: str = case["base_prompt"]
    role_text: str = case["role_text"]
    case_name: str = case["name"]

    print(f"\n{'─' * 60}")
    print(f"  Тест {case_idx:02d}: {case_name}")
    print(f"  Промпт: \"{base_prompt}\"")
    print(f"{'─' * 60}")

    # Генеруємо «нульовий» baseline (strength=0.0) окремо для JSON-звіту
    base_text = generate_with_steering(
        model, tokenizer, base_prompt,
        steering_vector, 0.0, TARGET_LAYER, device,
    )
    print(f"  Базовий текст (α=0.0):\n    \"{base_text}\"")

    # Кодуємо референсні тексти один раз
    base_emb = sbert_model.encode(base_text, convert_to_tensor=True)
    role_emb = sbert_model.encode(role_text, convert_to_tensor=True)

    results: list[dict] = []
    sim_to_base: list[float] = []
    sim_to_role: list[float] = []

    for strength in STEERING_STRENGTHS:
        generated = generate_with_steering(
            model, tokenizer, base_prompt,
            steering_vector, strength, TARGET_LAYER, device,
        )
        gen_emb = sbert_model.encode(generated, convert_to_tensor=True)

        cos_base: float = util.cos_sim(gen_emb, base_emb).item()
        cos_role: float = util.cos_sim(gen_emb, role_emb).item()
        sim_to_base.append(cos_base)
        sim_to_role.append(cos_role)

        results.append({
            "steering_strength": strength,
            "generated_text": generated,
            "cosine_similarity_to_base": round(cos_base, 4),
            "cosine_similarity_to_role": round(cos_role, 4),
        })

        preview = generated[:80] + ("..." if len(generated) > 80 else "")
        print(
            f"  α={strength:+.1f} | cos_base={cos_base:.4f} | cos_role={cos_role:.4f}\n"
            f"    → \"{preview}\""
        )

    # --- Збереження JSON ---
    json_payload = {
        "case_name": case_name,
        "base_prompt": base_prompt,
        "base_text": base_text,
        "role_text": role_text,
        "target_layer": TARGET_LAYER,
        "steering_strengths": STEERING_STRENGTHS,
        "results": results,
    }
    json_path = prompt_dir / "results.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(json_payload, f, ensure_ascii=False, indent=2)
    print(f"\n  💾 JSON: {json_path}")

    # --- Побудова індивідуального графіка ---
    chart_path = prompt_dir / "similarity_chart.png"
    _save_similarity_chart(
        strengths=STEERING_STRENGTHS,
        sim_to_base=sim_to_base,
        sim_to_role=sim_to_role,
        title=f"Activation Steering | {MODEL_NAME} | Layer {TARGET_LAYER}\nПромпт: \"{base_prompt}\"",
        path=chart_path,
    )
    print(f"  📊 Графік: {chart_path}")

    return {
        "case_name": case_name,
        "base_prompt": base_prompt,
        "sim_to_base": sim_to_base,
        "sim_to_role": sim_to_role,
    }


# ===========================================================================
# АГРЕГОВАНИЙ ГРАФІК ТА СТАТИСТИКА
# ===========================================================================

def compute_and_save_averages(
    case_results: list[dict],
    run_dir: Path,
) -> None:
    """
    Усереднює SBERT-криві по всіх тест-кейсах і зберігає:
      - average_summary.json  — середні значення та std для кожного α
      - average_similarity_chart.png — усереднений графік з shaded ±1σ

    Args:
        case_results: список словників, повернутих evaluate_test_case()
        run_dir:      корінь поточного запуску
    """
    n = len(case_results)
    k = len(STEERING_STRENGTHS)

    # Матриці [n_cases × n_strengths]
    base_matrix = np.array([r["sim_to_base"] for r in case_results])  # [n, k]
    role_matrix = np.array([r["sim_to_role"] for r in case_results])  # [n, k]

    avg_base = base_matrix.mean(axis=0)   # [k]
    avg_role = role_matrix.mean(axis=0)   # [k]
    std_base = base_matrix.std(axis=0)    # [k]
    std_role = role_matrix.std(axis=0)    # [k]

    print(f"\n{'=' * 60}")
    print(f"📐 Усереднення по {n} тест-кейсах:")
    print(f"{'─' * 60}")
    print(f"  {'α':>6}  {'avg_base':>10}  {'±σ':>8}  {'avg_role':>10}  {'±σ':>8}")
    print(f"  {'─' * 6}  {'─' * 10}  {'─' * 8}  {'─' * 10}  {'─' * 8}")
    for i, strength in enumerate(STEERING_STRENGTHS):
        print(
            f"  {strength:>+6.1f}  {avg_base[i]:>10.4f}  {std_base[i]:>8.4f}"
            f"  {avg_role[i]:>10.4f}  {std_role[i]:>8.4f}"
        )

    # --- Збереження зведеного JSON ---
    summary = {
        "model": MODEL_NAME,
        "target_layer": TARGET_LAYER,
        "n_test_cases": n,
        "test_case_names": [r["case_name"] for r in case_results],
        "steering_strengths": STEERING_STRENGTHS,
        "avg_sim_to_base": [round(float(v), 6) for v in avg_base],
        "std_sim_to_base": [round(float(v), 6) for v in std_base],
        "avg_sim_to_role": [round(float(v), 6) for v in avg_role],
        "std_sim_to_role": [round(float(v), 6) for v in std_role],
    }
    summary_path = run_dir / "average_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"\n💾 Зведений JSON: {summary_path}")

    # --- Усереднений графік ---
    avg_chart_path = run_dir / "average_similarity_chart.png"
    _save_average_chart(
        strengths=STEERING_STRENGTHS,
        avg_base=avg_base, std_base=std_base,
        avg_role=avg_role, std_role=std_role,
        n_cases=n,
        path=avg_chart_path,
    )
    print(f"📊 Усереднений графік: {avg_chart_path}")


# ===========================================================================
# УТИЛІТИ ПОБУДОВИ ГРАФІКІВ
# ===========================================================================

def _save_similarity_chart(
    strengths: list[float],
    sim_to_base: list[float],
    sim_to_role: list[float],
    title: str,
    path: Path,
) -> None:
    """Будує та зберігає лінійний графік схожості для одного тест-кейсу."""
    fig, ax = plt.subplots(figsize=(10, 6))

    ax.plot(
        strengths, sim_to_base,
        marker="o", linewidth=2.2, color="#2563EB",
        label="Подібність до Base Text",
    )
    ax.plot(
        strengths, sim_to_role,
        marker="s", linewidth=2.2, color="#DC2626",
        label="Подібність до Role Text (референс)",
    )

    ax.axvline(x=0.0, color="gray", linestyle="--", alpha=0.5, linewidth=1.2)
    ax.set_xlabel("Steering Strength (α)", fontsize=13)
    ax.set_ylabel("Cosine Similarity (SBERT)", fontsize=13)
    ax.set_title(title, fontsize=12)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.xaxis.set_major_locator(ticker.FixedLocator(strengths))
    ax.set_ylim(0, 1.05)

    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def _save_average_chart(
    strengths: list[float],
    avg_base: np.ndarray,
    std_base: np.ndarray,
    avg_role: np.ndarray,
    std_role: np.ndarray,
    n_cases: int,
    path: Path,
) -> None:
    """
    Будує та зберігає усереднений графік із смугами ±1σ (shaded area).
    Доводить загальну працездатність методу незалежно від конкретного промпту.
    """
    xs = np.array(strengths)

    fig, ax = plt.subplots(figsize=(11, 7))

    # Синя крива — подібність до базового тексту
    ax.plot(xs, avg_base, marker="o", linewidth=2.5, color="#2563EB",
            label="Середня подібність до Base Text")
    ax.fill_between(xs, avg_base - std_base, avg_base + std_base,
                    alpha=0.15, color="#2563EB", label="±1σ (base)")

    # Червона крива — подібність до референсного (role) тексту
    ax.plot(xs, avg_role, marker="s", linewidth=2.5, color="#DC2626",
            label="Середня подібність до Role Text (концепт)")
    ax.fill_between(xs, avg_role - std_role, avg_role + std_role,
                    alpha=0.15, color="#DC2626", label="±1σ (role)")

    ax.axvline(x=0.0, color="gray", linestyle="--", alpha=0.5, linewidth=1.2)

    # Анотація: де role > base (ефективна зона steering)
    cross_indices = np.where(avg_role > avg_base)[0]
    if len(cross_indices) > 0:
        x_min = xs[cross_indices[0]]
        x_max = xs[cross_indices[-1]]
        ax.axvspan(x_min, x_max, alpha=0.06, color="#16A34A",
                   label=f"Зона ефективного steering")

    ax.set_xlabel("Steering Strength (α)", fontsize=13)
    ax.set_ylabel("Cosine Similarity (SBERT)", fontsize=13)
    ax.set_title(
        f"Activation Steering — Усереднений результат | {MODEL_NAME} | Layer {TARGET_LAYER}\n"
        f"Усереднено по {n_cases} тест-кейсах",
        fontsize=13,
    )
    ax.legend(fontsize=10, loc="lower right")
    ax.grid(True, alpha=0.3)
    ax.xaxis.set_major_locator(ticker.FixedLocator(strengths))
    ax.set_ylim(0, 1.05)

    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


# ===========================================================================
# ГОЛОВНА ФУНКЦІЯ
# ===========================================================================

def main() -> None:
    set_seed(SEED)

    # --- Пристрій ---
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"⚙️  Пристрій: {device}")

    # --- Завантаження Concept Vector ---
    vector_path = Path(VECTOR_PATH)
    if not vector_path.exists():
        raise FileNotFoundError(
            f"Не знайдено файл вектора: {vector_path.resolve()}\n"
            f"Спочатку запусти extract_concept.py і постав правильний VECTOR_PATH."
        )
    steering_vector: torch.Tensor = torch.load(vector_path, map_location="cpu")
    print(f"\n✅ Вектор завантажено: {vector_path}")
    print(f"   Форма: {list(steering_vector.shape)}  |  L2-норма: {steering_vector.norm().item():.4f}")

    # --- Завантаження GPT-2 ---
    print(f"\n📥 Завантаження {MODEL_NAME}...")
    tokenizer: GPT2Tokenizer = GPT2Tokenizer.from_pretrained(MODEL_NAME)
    tokenizer.pad_token = tokenizer.eos_token
    model: GPT2LMHeadModel = GPT2LMHeadModel.from_pretrained(MODEL_NAME)
    model.eval()
    model.to(device)

    num_layers: int = len(model.transformer.h)
    if not (0 <= TARGET_LAYER < num_layers):
        raise ValueError(
            f"TARGET_LAYER={TARGET_LAYER} виходить за межі [0, {num_layers - 1}]."
        )
    print(f"   Шарів: {num_layers}  |  Hidden size: {model.config.n_embd}")
    print(f"   Шар ін'єкції: {TARGET_LAYER}")

    # --- Завантаження SBERT ---
    print(f"\n📥 Завантаження SentenceTransformer ({SBERT_MODEL_NAME})...")
    sbert_model: SentenceTransformer = SentenceTransformer(SBERT_MODEL_NAME)

    # --- Папка запуску ---
    run_dir = create_run_dir()

    # =========================================================================
    # ГОЛОВНИЙ ЦИКЛ — проходимо по всіх TEST_CASES
    # =========================================================================
    print(f"{'=' * 60}")
    print(f"🚀 SWEEP: {len(TEST_CASES)} тест-кейси × {len(STEERING_STRENGTHS)} значень α")
    print(f"{'=' * 60}")

    all_case_results: list[dict] = []

    for idx, case in enumerate(TEST_CASES, start=1):
        prompt_dir = create_prompt_dir(run_dir, idx)

        case_result = evaluate_test_case(
            model=model,
            tokenizer=tokenizer,
            sbert_model=sbert_model,
            steering_vector=steering_vector,
            case=case,
            case_idx=idx,
            prompt_dir=prompt_dir,
            device=device,
        )
        all_case_results.append(case_result)

    # =========================================================================
    # АГРЕГУВАННЯ — середнє по всіх тест-кейсах
    # =========================================================================
    compute_and_save_averages(all_case_results, run_dir)

    # --- Фінальний підсумок ---
    print(f"\n{'=' * 60}")
    print("✅ ЗАВЕРШЕНО! Усі результати збережено у:")
    print(f"   {run_dir.resolve()}")
    print(f"   ├── prompt_01/  ...  prompt_{len(TEST_CASES):02d}/")
    print(f"   │     ├── results.json")
    print(f"   │     └── similarity_chart.png")
    print(f"   ├── average_summary.json")
    print(f"   └── average_similarity_chart.png")
    print(f"{'=' * 60}\n")


if __name__ == "__main__":
    main()
