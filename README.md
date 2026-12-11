# Селективная персонализация ранжирования ответов LLM

**Selective Personalization of LLM Response Ranking with Split Conformal Risk Control**

Исследовательский репозиторий с программной реализацией гибридного персонализатора ответов больших языковых моделей и селективного переключателя на основе Split Conformal Risk Control.

> **English Summary.** Given a prompt $q$, $K=4$ candidate LLM responses, and a short causal user click history $H_u$ ($n \le 20$), unconditional personalization often degrades accuracy on queries where a population baseline is already correct. We pair a strong history-free **Branch A** ranker (`Pooled-GBDT` / LightGBM) with a **Branch B** hybrid personalizer combining per-user $L_2$-regularized multinomial logistic regression ($\Delta \hat{w}_u \in \mathbb{R}^{37}$ over 19 interpretable ArmoRM criteria, 15 style/structural features, and 3 scalar RM scores; solved in ~0.5 ms CPU via SciPy L-BFGS) with BF16 LoRA adapters (`Qwen3-8B` and `Gemma-4-E4B-it`), gated by a distribution-free **Split Conformal Risk Control** threshold $\hat{\tau}(\alpha)$ calibrated on held-out users $D_{\mathrm{cal}}$. On Community Alignment ($N=602$ held-out test users, 2,753 dialogues), the gated hybrid at $\alpha=2\%$ achieves **51.2% accuracy** and **2.1% harm**, outperforming all 8 baselines (+3.0% rel vs. LightGBM, +2.7% vs. Gemma-4 LoRA, +4.0% vs. Qwen3 LoRA, +16.3% vs. ArmoRM-8B, +18.9% vs. Skywork-8B) with $4\times$ lower harm than standalone LoRA.

---

## Архитектура метода

1. **Ветвь А (базовая модель без истории):** градиентный бустинг `Pooled-GBDT` (`LightGBM`) на признаках ответа и их отклонениях внутри четвёрки кандидатов `[X, X - mean_g(X)]` с температурной калибровкой вероятностей $p_{\text{базы}}$.
2. **Ветвь Б (гибридный персонализатор):**
   - **Профиль вкуса $\Delta \hat{w}_u \in \mathbb{R}^{37}$:** выпуклая $L_2$-регуляризованная многоклассовая логистическая регрессия по прошлым кликам пользователя (19 критериев `ArmoRM-Llama3-8B-v0.1`, 15 стилевых/структурных признаков и 3 скалярные оценки RM: `ArmoRM`, `Skywork-Reward-V2-8B`, `Qwen3-Reranker-0.6B`), пересчитывается на CPU за **~0.5 мс** (`SciPy L-BFGS-B`):
     $$p_{\text{лог}}(k) = \operatorname{softmax}_k\!\bigl(\log p_{\text{базы}}(k) + \beta \cdot \Delta \hat{w}_u^\top \varphi(q, a_k)\bigr)$$
   - **Текстовый канал LoRA:** адаптеры BF16 PEFT LoRA ($r=16, \alpha=32$, контекст 8 192 токена) для открытых моделей `Qwen3-8B` и `Gemma-4-E4B-it`, обученные на 4-классовой кросс-энтропии по буквам `{A, B, C, D}`.
   - **Итоговый ансамбль** (веса и $\lambda, \beta$ подобраны строго на $D_{\text{val}}$, 132 пользователя):
     $$p_{\text{перс}} = 0.5 \cdot p_{\text{лог}} + 0.2 \cdot p_{\text{Qwen3}} + 0.3 \cdot p_{\text{Gemma4}}$$
3. **Селективный переключатель (Split Conformal Risk Control):** при расхождении прогнозов ($\hat{y}_{\text{перс}} \ne \hat{y}_{\text{базы}}$) переключение выполняется только если запас уверенности $s(x) = p_{\text{перс}}(\hat{y}_{\text{перс}}) - p_{\text{перс}}(\hat{y}_{\text{базы}}) > \hat{\tau}(\alpha)$, где порог $\hat{\tau}(\alpha)$ калибруется на отдельной выборке пользователей $D_{\text{cal}}$ ($m = 601$) с конечновыборочной поправкой $(m \hat{R}_{\text{cal}}(\tau) + 1)/(m + 1) \le \alpha$.

---

## Основные результаты

### 1. Community Alignment ($D_{\text{test}}$: все запросы — 602 польз., 2 753 диалога; уникальные запросы пользователей `USER_INITIATED` — 430 польз., 907 диалогов; $n = 20$)

| Модель | Класс подхода | История | Acc (`ALL`) | Harm (`ALL`) | Выигрыш гибрида (`ALL`) | Acc (`USER_INITIATED`) | Harm (`UI`) | Выигрыш гибрида (`UI`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `Qwen3-Reranker-0.6B` | Кросс-энкодер | Нет | 36.4% | 23.3% | +40.7% | 35.3% | 19.6% | +34.0% |
| `Qwen3-8B` (ICL) | Промптинг LLM | Да | 42.1% | 17.9% | +21.5% | 37.0% | 18.0% | +27.8% |
| `Skywork-Reward-V2-8B` | Reward-модель (8B) | Нет | 43.0% | 14.1% | +18.9% | 39.8% | 12.8% | +18.9% |
| `ArmoRM-8B` | 19-критериальная RM (8B) | Нет | 44.0% | 12.7% | +16.3% | 39.4% | 14.8% | +20.1% |
| `Gemma-4-E4B` (ICL) | Промптинг LLM | Да | 46.7% | 13.5% | +9.6% | 42.1% | 15.8% | +12.2% |
| `Qwen3-8B LoRA` (без отбора) | Дообучение LLM (LoRA) | Да | 49.2% | 8.7% | +4.0% | 44.1% | 12.3% | +7.3% |
| `LightGBM / Pooled-GBDT` (Ветвь А) | Градиентный бустинг | Нет | 49.7% | 0.0% | +3.0% | 44.7% | 0.0% | +5.7% |
| `Gemma-4-E4B LoRA` (без отбора) | Дообучение LLM (LoRA) | Да | 49.8% | 8.8% | +2.7% | 44.1% | 12.0% | +7.2% |
| Предлагаемый гибрид (без отбора) | Лог. регр. + LoRA | Да | 50.9% | 4.1% | +2.4% к базе | 47.3% | 5.9% | +5.6% к базе |
| **Предлагаемый гибрид ($\alpha = 2\%$)** | **Лог. регр. + LoRA + Split-CRC** | **Да** | **51.2%** | **2.1%** | **лучший** | **47.3%** | **2.9%** | **лучший** |

- **Уникальные пользовательские запросы (`USER_INITIATED`, написанные самими пользователями, а не авторами бенчмарка — 430 польз., 907 диалогов):** из-за отсутствия шаблонных промптов абсолютная точность ниже у всех моделей, а обе отдельные LoRA-модели (`Qwen3-8B LoRA` 44.1% и `Gemma-4-E4B LoRA` 44.1%) опускаются **ниже** базовой `LightGBM` (44.7%) при вреде 12.0–12.3%. Предлагаемый гибрид с переключателем ($\alpha = 2\%$) достигает **47.3% (47.30%)** при вреде **2.9%**, почти удваивая относительный выигрыш над `LightGBM` (**+5.7%** / +2.55 п.п., 95% кластерный бутстреп ДИ `[+0.21; +4.81]` п.п.) и опережая отдельные LoRA на **+7.2…+7.3%**, а внешние Reward-модели — на **+18.9…+20.1%**.
- **Диагностика LoRA ($n=0$ vs $n=20$):** почти весь прирост standalone LoRA (+6.8 п.п. у `Qwen3-8B`, +3.1 п.п. у `Gemma-4-E4B`) достигается уже при пустой истории ($n=0$); добавление 20 кликов даёт лишь +0.1…0.3 п.п.
- **Рост с длиной истории ($n = 0 \to 40$, фиксированная когорта 121 польз. × 5 разбиений):** профиль $\Delta w_u$ монотонно усиливает `Skywork-8B` (+9.0%) и `ArmoRM-8B` (+10.5%) и устойчиво улучшает все 4 базы при $n \ge 10$.

### 2. Дополнительные проверки переносимости и устойчивости

- **PRISM ($N=1\,309$, короткая история $n=4$):** базовая модель **72.5% → 72.9%** при доле ухудшений $< 0.5\%$ (против 71.1% у `Skywork-8B` и 67.6% у `Qwen3-8B` ICL).
- **Контроль фактора длины (OLS-ортогонализация, остаточная корреляция $< 10^{-9}$):** сохраняется **80–84%** прироста при $n=20$ и **88–93%** при $n=40$.
- **Классические каталоги (MovieLens 32M и Jester):** при короткой истории (`Jester`, $n=5$: 62.7% → 61.9% без отбора vs **63.3%** при $\alpha=2\%$) переключатель переводит персонализацию из минуса в плюс; на длинной истории (`MovieLens 32M`, $n=200$: 66.0% → 68.8% без отбора vs 68.0% при $\alpha=2\%$) порог $\alpha$ целесообразно ослаблять.

---

## Структура репозитория

```text
llm-selective-personalization/
├── README.md
├── requirements.txt
├── .gitignore
├── results/
│   └── summary_metrics.json
├── src/
│   ├── __init__.py
│   ├── config.py          # Конфигурация моделей, 19 осей ArmoRM и гиперпараметров
│   ├── data.py            # Подготовка CA, PRISM, MovieLens 32M, Jester и разбиения
│   ├── features.py        # 15 стилевых признаков, GPU-кеши RM/Emb и OLS-контроль длины
│   ├── baseline.py        # Ветвь А (LightGBM Pooled-GBDT), линейная база и Frozen ICL
│   ├── personalizer.py    # Ветвь Б (L2-лог. регрессия Δw_u, L-BFGS) и гибрид 0.5/0.2/0.3
│   ├── lora_finetune.py   # BF16 LoRA (Qwen3-8B, Gemma-4-E4B) и контроль n=0 vs n=20
│   ├── selective_gate.py  # Split Conformal Risk Control τ̂(α), α-кривая и бутстреп ДИ
│   └── evaluation.py      # Единый протокол экспериментов 1–4 и проверок переносимости
└── scripts/
    ├── run_experiments.py # CLI-запуск подготовки, признаков, обучения и оценки
    └── plot_figures.py    # Генерация 4 чёрно-белых графиков из results/summary_metrics.json
```

---

## Использование (CLI)

```bash
# 1. Установка зависимостей
pip install -r requirements.txt

# 2. Генерация 4 основных графиков по сохранённым сводным метрикам
python3 scripts/plot_figures.py --metrics results/summary_metrics.json --out-dir figures/

# 3. Полный пайплайн (при наличии исходных датасетов в data/raw/ и GPU для кеша/LoRA)
python3 scripts/run_experiments.py prepare --dataset ca
python3 scripts/run_experiments.py extract --dataset ca --all-backbones
python3 scripts/run_experiments.py train-baseline
python3 scripts/run_experiments.py train-lora --model qwen3 --examples-json data/processed/ca/lora_examples.json
python3 scripts/run_experiments.py train-lora --model gemma4 --examples-json data/processed/ca/lora_examples.json
python3 scripts/run_experiments.py run-hybrid
python3 scripts/run_experiments.py verify-length
```
