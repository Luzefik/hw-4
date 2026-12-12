---
title: Homework 4 -- Ukrainian School Math with Small LLMs | HW4 | UCU AI 2026
author: Кульбаба Андрій
course: Artificial Intelligence · UCU
date: 12-12-2026
---

## Introduction

У цій роботі потрбіно було нвичти оделі ШІ на тестаї математики українською мовою рівня пятого класу ЗОШ. Основним заваднням буор итренування машин на рівнімалих за розміром моделей, а саме рощзгялнуто

- `google/gemma-3-4b-it`, a multilingual 4B model;
- `INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0`, the same model further trained on Ukrainian.

Тобто всього вони місти 4 мільрди параметри.

Тренувальний датасет містив 1526 problems with answers, hints, and typical wrong answers; the test set has 3,561. Predict the numeric answer for every row in test.csv. Метрикою була -- accuracy.

## Method

### 1. Розбиття

У цій роботі було поділено датаес на train та val. ми використали метод Hold-out, згідно умови завданян Both Gemma-3-4B and MamayLM-4B evaluated on the same validation split. At least three prompting strategies compared, e.g. zero-shot, chain-of-thought, few-shot examples from train.csv, plan-then-solve, self-consistency, tool use (the model writes an expression or code that you execute). Accuracy per skill and an analysis of typical errors.. дані test були викоирстанні тальі для фінальнох перевірки.

### 2. Промптинг

Промтинрг -- це підхід моделі для того аби повідомти методи якими повнниа вокористиуватися аби розязатиа щалачу. радшу не методи а при клади іструкцій. у цій роботі використано

| стратегія | опис |
|---|---|
| `direct` | команда дати строго кортоку відпоідь -- лише число  |
| `cot` | chain of thought: поясни коден свій крок та таким методом ми збільшуємо імовірнсть вгадати настпуний токен, оскільки попердні токени в послідовності  `Відповідь: <число>` |
| `fewshot` | `cot` + декліька випдакових прикладів. Перед задачею даються 4 пари «задача → розвʼязок» з train part, з різних навичок. навчання прикладами в контексті (hint as the reasoning) |
| `fewshot_knn` | `cot` + Задача перетворюється на вектор TF-IDF символьних 2–4-грам, і беруться 4 найближчі задачі з train part, найближча стоїть останньою (char TF-IDF) |
| `plan` | Напиши план спреуш а поітм дій за ним |
| `tool` | не рахуй сам (не вшадуй настпний токен), а використай інстурмент для обслиень відповідь |
| `sc_cot`, `sc_tool` | Те саме запитання 8 разів із семплюванням, і обирається найчастіша відповідь|
| `vote` | 16 відповідей разом. Найкраще, бо помилки різної природи: CoT помиляється в арифметиці, код у плані, тож вони рідко збігаються в одному хибному числі |

### 3. Fine-tuning

Ми маємо 3 джерела даних

- Train part: 1144 задачі з train.csv
- Drills: 2400 згенерованих задач
- Задачі від Qwen: 749

Drills -- це функції по типу. вони дують так, що ми генеруємо птсунй однакі за ксомвою, проте різні за знеченнями питання.

```python
def drills(n, rng):
    def dec(digits, places):
        return Fraction(rng.randint(10 ** (digits - 1), 10 ** digits - 1), 10 ** places)

    def show(x):
        return f'{float(x):.6f}'.rstrip('0').rstrip('.').replace('.', ',')

    def big_add():
        a, b = rng.randint(10 ** 3, 10 ** 7), rng.randint(10 ** 3, 10 ** 7)
        return f'Обчисли: {a} + {b}', Fraction(a + b)

    def big_sub():
        a, b = sorted((rng.randint(10 ** 3, 10 ** 7), rng.randint(10 ** 3, 10 ** 7)), reverse=True)
        return f'Обчисли: {a} - {b}', Fraction(a - b)

    def multiply():
        a, b = rng.randint(12, 999), rng.randint(12, 99)
        return f'Обчисли: {a} · {b}', Fraction(a * b)

    def decimal_add():
        a, b = dec(rng.randint(2, 5), rng.randint(1, 3)), dec(rng.randint(2, 5), rng.randint(1, 3))
        return f'Обчисли: {show(a)} + {show(b)}', a + b

    def decimal_sub():
        a, b = dec(rng.randint(2, 5), rng.randint(1, 3)), dec(rng.randint(2, 5), rng.randint(1, 3))
        a, b = max(a, b), min(a, b)
        return f'Обчисли: {show(a)} - {show(b)}', a - b

    def decimal_mul():
        a, b = dec(rng.randint(2, 3), 1), dec(2, 1)
        return f'Обчисли: {show(a)} · {show(b)}', a * b

    def rounding():
        x, (name, places) = dec(6, 4), rng.choice([('десятих', 1), ('сотих', 2), ('одиниць', 0)])
        scale = 10 ** places
        return f'Округли число {show(x)} до {name}.', Fraction(math.floor(x * scale + Fraction(1, 2)), scale)

    def reduce():
        a, b, k = rng.randint(2, 12), rng.randint(13, 30), rng.randint(2, 12)
        value = Fraction(a, b)
        part, answer = rng.choice([('чисельник', value.numerator), ('знаменник', value.denominator)])
        return f'Скороти дріб {a * k}/{b * k} до нескоротного. Запиши {part} отриманого дробу.', Fraction(answer)

    def gcd_lcm():
        a, b = rng.randint(6, 120), rng.randint(6, 120)
        name, f = rng.choice([('НСД', math.gcd), ('НСК', math.lcm)])
        return f'Знайди {name}({a}; {b}).', Fraction(f(a, b))

    def percent():
        p, x = rng.randint(1, 19) * 5, rng.randint(1, 60) * 20
        return f'Знайди {p}% від числа {x}.', Fraction(p * x, 100)

    def fraction_part():
        d = rng.randint(2, 12)
        a = rng.choice([k for k in range(d + 1, 12 * d) if math.gcd(k, d) == 1 and k % d])
        if rng.random() < 0.5:
            return f'Перетвори дріб {a}/{d} на мішане число. Чому дорівнює його дробова частина?', Fraction(a % d, d)
        return f'Перетвори дріб {a}/{d} на мішане число. Чому дорівнює його ціла частина?', Fraction(a // d)

    def round_whole():
        x, (name, scale) = rng.randint(100, 999999), rng.choice([('десятків', 10), ('сотень', 100), ('тисяч', 1000)])
        return f'Округли {x} до {name}.', Fraction((x + scale // 2) // scale * scale)

    def reduce_by():
        g, a, b = rng.randint(2, 20), rng.randint(1, 15), rng.randint(2, 15)
        while math.gcd(a, b) != 1 or a == b:
            a, b = rng.randint(1, 15), rng.randint(2, 15)
        return f'На яке найбільше натуральне число можна поділити і чисельник, і знаменник дробу {a * g}/{b * g}?', Fraction(g)

    def before_discount():
        p = rng.choice([5, 10, 15, 20, 25, 30, 40, 50, 60, 75])
        price = rng.randint(2, 200) * 100 // math.gcd(100, p)
        return f'Товар подешевшав на {p}%, тобто на {price * p // 100} грн. Яка була ціна товару до знижки (у гривнях)?', Fraction(price)

    def tonnes():
        t, c = rng.randint(1, 40), rng.randint(1, 9)
        return rng.choice([(f'Скільки центнерів у {t} т {c} ц?', Fraction(t * 10 + c)),
                           (f'Скільки тонн у {t * 10} ц?', Fraction(t)),
                           (f'Скільки кілограмів у {t} ц?', Fraction(t * 100))])

    kinds = [big_add, big_sub, multiply, decimal_add, decimal_sub, decimal_mul, rounding, reduce, gcd_lcm, percent,
             fraction_part, round_whole, reduce_by, before_discount, tonnes]
    rows = [(kind.__name__, *kind()) for kind in (kinds[i % len(kinds)] for i in range(n))]
    frame = pd.DataFrame(rows, columns=['skill', 'question', 'gold']).drop_duplicates('question').reset_index(drop=True)
    return frame.assign(id=[f'drill-{i}' for i in frame.index])
```

Також задачу генеруйє Qwen. Модель сама придууюм сюжет та констектс задачі, що компенсує обчденість поперднії підходів (там тільки у нас коротке наказове речення зі змною числе). Так моедль учень може отримати дані більеш про когеткст.

опісля вичтаель Вчитель Qwen3-4B генерує 4 споби задач. самій моделі було презентовано. тоді вона мусть презентувати задау

```python
WRITE_PROMPT = ('Ось задача з математики для 5 класу:\n\n{question}\n\nПридумай нову задачу на ту саму тему: інший сюжет, інші числа, '
                'відповідь -- одне число. Напиши українською лише умову нової задачі, без розв\'язання та відповіді.')
seeds = fit_rows.sample(N_WRITTEN, replace=N_WRITTEN > len(fit_rows), random_state=SEED).reset_index(drop=True)
written = generate('teacher', {'write': ([[{'role': 'user', 'content': WRITE_PROMPT.format(question=q)}] for q in seeds.question],
                                         {**GREEDY, 'temperature': 1.0, 'top_p': 0.95, 'max_tokens': 256})})['write']
written_rows = pd.DataFrame({'skill': seeds.skill, 'question': [w[0]['text'].strip() for w in written],
                             'ok': [w[0]['finish'] == 'stop' and not FOREIGN.search(w[0]['text']) for w in written]})
written_rows['question'] = written_rows.question.str.replace(r'^\W*(?:Нова задача|Задача|Умова)\W*[:.]\W*', '', regex=True)
written_rows = written_rows[written_rows.ok & written_rows.question.str.contains(r'\d')].drop_duplicates('question')
log.info(f'written problems: {len(written)} generated, {len(written_rows)} usable before the val/test filter')
written_rows = drop_reserved(written_rows)
written_rows['id'] = [f'written-{i}' for i in written_rows.index]

written_solved = teacher_solve(written_rows, 'written')
agreed = []
for i in range(len(written_rows)):
    values = [v for fmt in FORMATS for v in written_solved[fmt][1][i]]
    winner = vote(values)
    agreed.append(winner if np.mean([same(v, winner) for v in values]) >= WRITTEN_AGREE else None)
written_rows['gold'] = agreed
keep = written_rows.gold.notna().to_numpy()
written_solved = {fmt: tuple([x for x, k in zip(part, keep) if k] for part in parts) for fmt, parts in written_solved.items()}
written_rows = written_rows[keep].reset_index(drop=True)
written_examples, funnel_written = verified_examples(written_rows, written_solved, 'written')
log.info(f'written problems: {len(written)}, agreed: {len(written_rows)}, examples: {len(written_examples)} | {dict(funnel_written)}')

data_table = pd.Series(Counter((e['source'], e['fmt']) for e in teacher_examples + drill_examples + written_examples)).unstack()
display(data_table)
```

далі фільтрружмо заачі підвпдно до формту, перевіряжмо тектс та кгренктість всього тексту.

- 3749 прикладів: лише train part
- 14 279 прикладів: train part + drills + задачі Qwen

ми маємо два різних підходи

- SFT + LoRA $\to$ sft: MamayLM, 2 епохи, 22 хв
- SFT + LoRA $\to$ sft-synth: MamayLM, 2 епохи, 88 хв
- DPO $\to$ dpo: 3422 пари: добрий vs хибний
- Оцінка на val (382 задачі): ті самі промпти: `cot`, `tool`, `sc_cot`, `sc_tool`, `vote`

дані
навчання ваг
генерація і перевірка

відповідно

#### SFT (Supervised Fine-Tuning) і LoRA (Low-Rank Adaptation)

Це етап адаптації базової моделі на розміченому датасеті у форматі пар «запит — ідеальна відповідь» (інструкцій або діалогів).

LoRA (Low-Rank Adaptation / Низькорангова адаптація). Це техніка параметрично-ефективного донавчання (PEFT). Замість зміни величезних матриць ваг базової моделі, основні ваги «заморожуються», а поруч додаються дві маленькі навчальні матриці низького рангу (A та B). Оновлюються лише вони (зазвичай це 0,1–3% від усіх параметрів).

#### SFT-synth

SFT-synth (Supervised Fine-Tuning on Synthetic Data) — це метод донавчання мовних моделей, при якому навчальний датасет («запит — відповідь») генерується не людьми, а іншою, зазвичай потужнішою нейромережею (моделлю-вчителем).

#### DPO

DPO (Direct Preference Optimization — пряма оптимізація вподобань) — це алгоритм вирівнювання (alignment) мовних моделей, який навчає їх відповідати в потрібному стилі та уникати небажаної поведінки на основі парного порівняння відповідей, без необхідності створювати складну модель винагороди (Reward Model)

1. Формат даних (Preference Dataset). Замість однієї правильної відповіді (як у SFT), для кожного запиту подається пара:
   - prompt — запит користувача.
   - chosen — хороша, бажана відповідь (наприклад, згенерована потужною моделлю або відредагована людиною).
   - rejected — погана відповідь (часто згенерована самою моделлю після етапу SFT, але занадто довга, груба або з помилкою).

## Results

![Навички, тип відповіді й довжина задач у train і test](images/eda.png)

| показник | значення |
|---|---|
| val / train part | 382 / 1144 задачі |
| стандартна похибка точності val, $\sqrt{p(1-p)/n}$ при $p = 0.85,\ n = 382$ | $0.018$ |
| задачі train зі спільним шаблоном | $95.5\%$ |
| задачі val із шаблоном з train part | $94.2\%$ |
| задачі test із шаблоном з train | $96.0\%$ |


| стратегія | Gemma-3-4B | MamayLM-4B |
|---|---:|---:|
| `direct` | 0.720 | 0.712 |
| `cot` | 0.851 | 0.843 |
| `fewshot` | 0.759 | 0.736 |
| `fewshot_knn` | 0.921 | 0.785 |
| `plan` | 0.901 | 0.861 |
| `tool` | 0.872 | 0.846 |
| `sc_cot` (8 семплів) | 0.945 | 0.908 |
| `sc_tool` (8 семплів) | 0.908 | 0.901 |
| `vote` (16 семплів) | **0.961** | **0.948** |
| частка без відповіді, `tool` | $2.4\%$ | $4.2\%$ |

Вчитель Qwen3-4B: `cot` 0.937, `tool` 0.935.

![Точність стратегій промптингу на val](images/prompting.png)


![Точність за навичками на val](images/skills_prompting.png)


| тип помилки | MamayLM `cot` | Gemma `vote` | sft `vote` |
|---|---:|---:|---:|
| хибний план (other) | 25 | 4 | 0 |
| хибна рівність | 13 | 2 | 0 |
| типова помилка з train.csv | 12 | 4 | 0 |
| близько (у межах $5\%$) | 8 | 2 | 0 |
| десяткова кома / степінь 10 | 2 | 3 | 0 |

![Хибні відповіді на val за типом](images/error_types.png)


| джерело | задач | спроб вчителя cot / tool | правильних cot / tool | прикладів cot / tool |
|---|---:|---:|---:|---:|
| train part | 1144 | 4576 / 4576 | 4390 / 4255 | 2205 / 1544 |
| drills | 2400 | 9600 / 9600 | 8513 / 8602 | 4503 / 3357 |
| задачі від Qwen ($1500 \to 903 \to 749$) | 749 | 2996 / 2996 | 2959 / 2943 | 1492 / 1178 |
| **разом** | | | | **3749 (sft) / 14 279 (sft-synth)** |


| етап | дані | оновлень | час | втрата / margin |
|---|---|---:|---:|---|
| sft | 3749 прикладів | 469 | 21.9 хв | $L_{SFT}: 0.28 \to 0.09$ |
| sft-synth | 14 279 прикладів | 1785 | 87.5 хв | $L_{SFT}: 0.23 \to 0.08$ |
| dpo (від sft) | 3422 пари | 214 | 29.6 хв | $\text{margin}: 0.6 \to 59.1$, ranked right $62\% \to 97\%$, $\beta = 0.1$ |

LoRA $W' = W + \frac{\alpha}{r} BA$, $r = 16$, $\alpha = 32$, dropout $0.05$ на `q, k, v, o, gate, up, down` мовної моделі: $29.8 \cdot 10^6$ параметрів ($\approx 0.7\%$), пік GPU $11.8$–$12.6$ ГБ, RTX 5090 Laptop.

| модель | `cot` | `tool` | `sc_cot` | `sc_tool` | `vote` |
|---|---:|---:|---:|---:|---:|
| MamayLM (база) | 0.843 | 0.846 | 0.908 | 0.901 | 0.948 |
| sft | 0.958 | 0.982 | 0.979 | 0.982 | **1.000** |
| sft-synth | 0.969 | 0.976 | 0.984 | 0.982 | **1.000** |
| dpo | 0.880 | 0.982 | 0.963 | 0.990 | 0.997 |
| обрізано, dpo | $2.9\%$ | $0\%$ | $1.3\%$ | $0\%$ | $1.3\%$ |

![Втрата SFT](images/sft_loss.png)

![Навчання DPO: margin](images/dpo_training.png)

| крок | точність | різниця з `gemma \| vote` | $95\%$ ДІ |
|---|---:|---:|---|
| sft \| vote | 1.000 | $+0.039$ | $[+0.021,\ +0.060]$ |
| sft-synth \| vote | 1.000 | $+0.039$ | $[+0.021,\ +0.060]$ |
| dpo \| vote | 0.997 | $+0.037$ | $[+0.018,\ +0.058]$ |
| sft-synth \| cot | 0.969 | $+0.008$ | $[-0.016,\ +0.034]$ |

![Різниця з найкращим промптингом, 95% paired bootstrap](images/summary_bootstrap.png)

![Точність за навичками: база, найкращий промптинг, фінал](images/skills_final.png)


| сабміт | val | Kaggle public |
|---|---:|---:|
| sft \| vote | 1.000 | ? |
| sft-synth \| vote | 1.000 | ? |

## Відповідність правилам


- На test відповідає лише MamayLM (донавчена); Gemma і MamayLM -- єдині моделі, чиї відповіді пішли в сабміт.
- Qwen3-4B -- лише вчитель: писав розвʼязки для навчання і нові задачі; test-задач не бачив і на них не відповідав (у коді: MODELS['teacher'] "never answers test rows").
- tool: модель пише програму, ноутбук її лише виконує (пісочниця: перевірка AST, окремий процес, таймаут); розвʼязувачів задач вручну не писали.
- Витік: val відділено до будь-якого навчання (assert: немає спільних id і текстів); синтетичні задачі, що збігаються з val або test, відкинуто (drop_reserved); test використано лише для сабмітів.
- Дані: лише train.csv / test.csv змагання, без зовнішніх копій; пропрієтарні LLM не генерували й не розмічали дані.
- AI-асистент (Claude) використовувався для написання коду ноутбука, зокрема генератора drills.

## Conclusion
- Найкращий промптинг: gemma | vote 0.961 (16 семплів cot + tool); direct 0.720 -> cot 0.851 -> sc_cot 0.945.
- MamayLM не кращий за Gemma у промптингу (vote 0.948 vs 0.961; fewshot_knn 0.785 vs 0.921).
- fewshot з hints як розвʼязком гірший за cot в обох моделей (0.759 / 0.736).
- SFT на перевірених розвʼязках Qwen3: cot 0.843 -> 0.958, vote 1.000; +0.039 до найкращого промптингу, 95% ДІ [+0.021, +0.060]. Учень перевершив вчителя (cot 0.937).
- Синтетика (sft-synth): різниця з sft у межах шуму val (±0.018); val насичений (1.000).
- DPO: cot 0.958 -> 0.880, обрізано 2.9%, margin ~59 -- негативний результат (твоя гіпотеза).
- Розбиття: v1 (групування за шаблоном) дав 1.000 на val і 0.930 на Kaggle; v2 повторює умови test (96% шаблонів знайомі).
- Kaggle: впиши фінальні бали.
- Обмеження: val насичений, vote дорогий (16 генерацій, ~27 хв на test), GRPO не запускали.
## Джерела

**Моделі**

1. Gemma Team (2025). *Gemma 3 Technical Report.* arXiv:2503.19786. Модель `google/gemma-3-4b-it`.
2. INSAIT (2025). *MamayLM-Gemma-3-4B-IT-v1.0.* Hugging Face: `INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0`.
3. Qwen Team (2025). *Qwen3 Technical Report.* arXiv:2505.09388. Модель `Qwen/Qwen3-4B` (вчитель).
