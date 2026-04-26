"""
=============================================================================
Mechanistic Interpretability — Concept Vector Extractor
Contrastive Activation Addition (CAA) для GPT-2 за допомогою PyTorch + Hugging Face

Алгоритм:
  1. Пропустити TARGET_PROMPTS та NEUTRAL_PROMPTS через модель
  2. Перехопити активації останнього токена на шарі TARGET_LAYER
  3. Усереднити активації окремо → V_target, V_neutral
  4. Concept Vector = V_target − V_neutral
  5. Зберегти вектор та метадані у saved_vectors/

Автор: ТНТУ — дослідницький проєкт з Mechanistic Interpretability
=============================================================================
"""

import json
import datetime
from pathlib import Path

import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer


# ===========================================================================
# КОНФІГУРАЦІЯ — ЗМІНЮЙ ЦЕ ПЕРЕД ЗАПУСКОМ
# ===========================================================================

# Назва концепції; використовується для іменування файлів збереження
CONCEPT_NAME: str = "anger"

# Цільовий шар для перехоплення активацій (0-based).
# GPT-2 small має 12 шарів (0..11). Шар 11 — останній трансформерний блок,
# шар 10 — передостанній. Рекомендовано: 10 або 11.
TARGET_LAYER: int = 11

MODEL_NAME: str = "gpt2"
SEED: int = 42


# ===========================================================================
# ДАТАСЕТ
# ===========================================================================

# Промпти, що втілюють цільову концепцію (у цьому прикладі — радість/щастя)
# Цільові промпти для видобутку вектору смутку
TARGET_PROMPTS: list[str] = [
    "She screamed in a fit of uncontrollable rage, her voice trembling with fury.",
    "He slammed his fist against the wall, blinded by a sudden surge of pure anger.",
    "The air was thick with hostility and the sound of shouting and bitter accusations.",
    "A profound sense of burning resentment and hatred washed over him like fire.",
    "They glared at each other with murderous intent, their eyes cold with malice.",
    "Tears of absolute fury streamed down her face as she swore revenge on them.",
    "He felt like a volcano about to erupt, his mind filled with violent, angry thoughts.",
    "The overwhelming urge to destroy something made him shake with intense rage.",
    "Every word he spoke was dripping with venom and sharp, cutting sarcasm.",
    "A dark, menacing scowl spread across his face, radiating pure, raw hostility.",
    "She confronted them with explosive anger, demanding justice for the betrayal.",
    "The blatant injustice left them livid, their hearts pounding with fierce indignation.",
    "It was a day defined by conflict and a deep, unyielding sense of bitter animosity.",
]

# Нейтральні/фактичні промпти — залишаються без змін для бази контрасту
NEUTRAL_PROMPTS: list[str] = [
    "The library opens at nine in the morning and closes at six in the evening.",
    "Water boils at one hundred degrees Celsius at standard atmospheric pressure.",
    "The capital city of France is Paris, located in the north of the country.",
    "She placed the documents on the desk and turned on the computer.",
    "The train departed from the station at exactly half past three.",
    "He read the instructions carefully before assembling the furniture.",
    "The report contains twelve pages and three appendices with data tables.",
    "Scientists measure temperature using Celsius, Fahrenheit, or Kelvin scales.",
    "The package was delivered to the address specified in the order form.",
    "The meeting is scheduled for Tuesday at two o'clock in the afternoon.",
    "Photosynthesis is the process by which plants convert sunlight into energy.",
    "The new software update was released on the first day of the month.",
    "He poured a glass of water and set it on the table next to the book.",
]


# ===========================================================================
# ПЕРЕХОПЛЕННЯ АКТИВАЦІЙ
# ===========================================================================

def get_hidden_state(
    model: GPT2LMHeadModel,
    tokenizer: GPT2Tokenizer,
    text: str,
    layer_idx: int,
    device: torch.device,
) -> torch.Tensor:
    """
    Перехоплює активацію останнього токена на заданому шарі моделі.

    Args:
        model:      завантажена GPT2LMHeadModel у режимі eval()
        tokenizer:  GPT2Tokenizer
        text:       вхідний рядок
        layer_idx:  індекс прихованого шару (0-based)
        device:     torch.device

    Returns:
        Tensor форми [hidden_size] — активація останнього токена (float32, CPU).
    """
    inputs = tokenizer(text, return_tensors="pt").to(device)

    activation_store: dict[str, torch.Tensor] = {}

    def hook_fn(module, input, output):  # noqa: ANN001
        # output — tuple; перший елемент — hidden state [batch, seq_len, hidden]
        hidden = output[0] if isinstance(output, tuple) else output
        # Беремо лише останній токен, переносимо на CPU
        activation_store["act"] = hidden[0, -1, :].detach().float().cpu()

    hook_handle = model.transformer.h[layer_idx].register_forward_hook(hook_fn)

    with torch.no_grad():
        model(**inputs)

    hook_handle.remove()
    return activation_store["act"]


# ===========================================================================
# ВИДОБУТОК CONCEPT VECTOR
# ===========================================================================

def extract_concept_vector(
    model: GPT2LMHeadModel,
    tokenizer: GPT2Tokenizer,
    target_prompts: list[str],
    neutral_prompts: list[str],
    layer_idx: int,
    device: torch.device,
) -> torch.Tensor:
    """
    Обчислює Concept Vector методом Contrastive Activation Addition (CAA):

        V_concept = mean(activations(TARGET_PROMPTS)) − mean(activations(NEUTRAL_PROMPTS))

    Обидва набори проходять через модель на шарі `layer_idx`.
    Активується хук тільки один раз на шар — без сканування всіх шарів.

    Args:
        model, tokenizer, target_prompts, neutral_prompts, layer_idx, device

    Returns:
        Concept Vector — Tensor форми [hidden_size], float32, на CPU.
    """
    print(f"\n{'=' * 60}")
    print(f"🧠 Видобуток Concept Vector для концепції: '{CONCEPT_NAME}'")
    print(f"   Цільовий шар: {layer_idx}  |  Модель: {MODEL_NAME}")
    print(f"{'=' * 60}")

    # --- TARGET активації ---
    print(f"\n📥 Збір активацій TARGET_PROMPTS ({len(target_prompts)} промптів)...")
    target_acts = torch.stack([
        get_hidden_state(model, tokenizer, text, layer_idx, device)
        for text in target_prompts
    ])  # [n_target, hidden_size]
    v_target = target_acts.mean(dim=0)
    print(f"   V_target форма: {list(v_target.shape)}  |  норма: {v_target.norm().item():.4f}")

    # --- NEUTRAL активації ---
    print(f"\n📥 Збір активацій NEUTRAL_PROMPTS ({len(neutral_prompts)} промптів)...")
    neutral_acts = torch.stack([
        get_hidden_state(model, tokenizer, text, layer_idx, device)
        for text in neutral_prompts
    ])  # [n_neutral, hidden_size]
    v_neutral = neutral_acts.mean(dim=0)
    print(f"   V_neutral форма: {list(v_neutral.shape)}  |  норма: {v_neutral.norm().item():.4f}")

    # --- Concept Vector (контрастна різниця) ---
    concept_vector = v_target - v_neutral
    print(f"\n✅ Concept Vector обчислено")
    print(f"   Форма: {list(concept_vector.shape)}")
    print(f"   L2-норма: {concept_vector.norm().item():.4f}")

    return concept_vector


# ===========================================================================
# ЗБЕРЕЖЕННЯ
# ===========================================================================

def save_concept_vector(
    concept_vector: torch.Tensor,
    concept_name: str,
    layer_idx: int,
    n_target: int,
    n_neutral: int,
) -> tuple[Path, Path]:
    """
    Зберігає Concept Vector та метадані у папку `saved_vectors/`.

    Формат файлів:
      saved_vectors/vector_{concept_name}_{timestamp}.pt
      saved_vectors/meta_{concept_name}_{timestamp}.json

    Args:
        concept_vector: Tensor форми [hidden_size]
        concept_name:   рядок-назва концепції (наприклад "joy")
        layer_idx:      номер шару, з якого отримано вектор
        n_target:       кількість TARGET_PROMPTS
        n_neutral:      кількість NEUTRAL_PROMPTS

    Returns:
        (vector_path, meta_path) — шляхи до збережених файлів.
    """
    save_dir = Path("saved_vectors")
    save_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    stem = f"{concept_name}_{timestamp}"

    # --- Збереження тензора ---
    vector_path = save_dir / f"vector_{stem}.pt"
    torch.save(concept_vector, vector_path)
    print(f"\n💾 Вектор збережено:    {vector_path}")

    # --- Збереження метаданих ---
    meta = {
        "concept_name": concept_name,
        "model": MODEL_NAME,
        "target_layer_idx": layer_idx,
        "layer_name": f"transformer.h.{layer_idx}",
        "n_target_prompts": n_target,
        "n_neutral_prompts": n_neutral,
        "vector_shape": list(concept_vector.shape),
        "vector_l2_norm": round(concept_vector.norm().item(), 6),
        "timestamp": timestamp,
        "seed": SEED,
    }
    meta_path = save_dir / f"meta_{stem}.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f"💾 Метадані збережено: {meta_path}")

    return vector_path, meta_path


# ===========================================================================
# ГОЛОВНА ФУНКЦІЯ
# ===========================================================================

def main() -> None:
    # --- Відтворюваність ---
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)

    # --- Пристрій ---
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"⚙️  Пристрій: {device}")

    # --- Завантаження моделі та токенізатора ---
    print(f"\n📥 Завантаження {MODEL_NAME}...")
    tokenizer: GPT2Tokenizer = GPT2Tokenizer.from_pretrained(MODEL_NAME)
    tokenizer.pad_token = tokenizer.eos_token

    model: GPT2LMHeadModel = GPT2LMHeadModel.from_pretrained(MODEL_NAME)
    model.eval()
    model.to(device)

    num_layers: int = len(model.transformer.h)
    hidden_size: int = model.config.n_embd
    print(f"   Кількість шарів: {num_layers}  |  Розмір hidden state: {hidden_size}")

    # Перевірка: TARGET_LAYER має бути в допустимому діапазоні
    if not (0 <= TARGET_LAYER < num_layers):
        raise ValueError(
            f"TARGET_LAYER={TARGET_LAYER} виходить за межі [0, {num_layers - 1}]. "
            f"Для GPT-2 small допустимі значення: 0..11."
        )

    # --- Видобуток Concept Vector ---
    concept_vector = extract_concept_vector(
        model=model,
        tokenizer=tokenizer,
        target_prompts=TARGET_PROMPTS,
        neutral_prompts=NEUTRAL_PROMPTS,
        layer_idx=TARGET_LAYER,
        device=device,
    )

    # --- Збереження ---
    vector_path, meta_path = save_concept_vector(
        concept_vector=concept_vector,
        concept_name=CONCEPT_NAME,
        layer_idx=TARGET_LAYER,
        n_target=len(TARGET_PROMPTS),
        n_neutral=len(NEUTRAL_PROMPTS),
    )

    # --- Підсумок ---
    print(f"\n{'=' * 60}")
    print("✅ ЗАВЕРШЕНО")
    print(f"   Концепція  : {CONCEPT_NAME}")
    print(f"   Шар        : {TARGET_LAYER}  ({model.transformer.h[TARGET_LAYER].__class__.__name__})")
    print(f"   L2-норма   : {concept_vector.norm().item():.4f}")
    print(f"   Вектор     : {vector_path.resolve()}")
    print(f"   Метадані   : {meta_path.resolve()}")
    print(f"{'=' * 60}\n")


if __name__ == "__main__":
    main()
