# PACE v2 — автоматический curriculum для RL-агента в лабиринтах

[Отчёт PDF](Отчёт.pdf) · [Анимации прохождений](policy-videos/) · [Результаты показанных попыток](policy-videos/manifest.json)

Исследовательское решение тестового задания Т-Банка на базе JaxUED. Teacher выбирает и мутирует обучающие лабиринты, используя норму градиента политики. Student — PPO с LSTM. Цель экспериментов — улучшить zero-shot solve rate относительно DR, PLR⊥ и ACCEL при одинаковом бюджете взаимодействий со средой.

В завершённой серии PACE v2 с требуемым интервалом сохранения 17 получено **38,33% ± 10,41 п.п.** на публичном expert dev. ACCEL получил **55,42% ± 17,06 п.п.** Преимущество перед ACCEL и PLR⊥ в этой серии не получено. Ранняя серия с интервалом 4 дала 54,58% ± 7,94 п.п. Обе серии и расхождение повторных запусков описаны в отчёте.

## Метод

Исходный PACE-PG вычисляет для каждого уровня квадрат L2-нормы градиента actor loss по готовому rollout. Advantage нормализуется по батчу. В градиент входят общие CNN/LSTM-слои и actor head. На его вычисление не расходуются дополнительные обучающие шаги среды.

В PACE v2 приоритет определяется близостью нормы к адаптивному порогу. Для квадрата нормы `g²` задаются

```text
C ← EMA текущего q-квантиля sqrt(g²)
x = g² / max(C, ε)²
score = (1 − β) xᵃ exp[a(1 − x)] + β x/(1 + x)
```

Первый положительный квантиль инициализирует порог. При отсутствии положительного квантиля порог сохраняется. В реализации `x` ограничен сверху значением 10¹² для численной устойчивости. Нечисловые и отрицательные входы исключаются из оценки квантиля и зануляются при расчёте приоритета.

Конфигурация **F03** использует `q=0.75`, `β=0.30`, `EMA=0.95`, `a=1`, `ε=1e-8`, без warmup. Первая компонента выделяет нормы около порога, Floor поддерживает ненулевой score при больших нормах. При смене порога пересчитываются приоритеты активных слотов по сохранённым градиентным наблюдениям.

Teacher использует штатный ACCEL, буфер на 4 000 уровней, rank-based prioritization с температурой 0,3, staleness 0,3, replay probability 0,8 и пять мутаций. При `exploratory_grad_updates=false` PPO обновляется только на replay. Новые и мутированные уровни проходят оценку для наполнения буфера.

Вероятность успеха напрямую в формулу не входит. При `p=0` и `p=1` возможен ненулевой градиент. Полезность такого сигнала для переноса проверяется экспериментально. В новых экспертных траекториях обнаружены частые возвраты в посещённые клетки. Эти наблюдения ограничивают интерпретацию score как меры полезности обучения, но не устанавливают причину каждого неудачного эпизода.

## Условия экспериментов

- Student сохраняет исходную архитектуру ActorCritic и гиперпараметры PPO. Опциональный возврат признаков actor head в текущем коде используется отдельными Lite-экспериментами. В F03 он отключён.
- Полный бюджет составляет 30 000 раундов × 32 среды × 256 шагов = **245 760 000 обучающих шагов среды**.
- Seeds полных серий — **0, 1, 2**. Шаги Adam учитываются отдельно, поскольку Teacher определяет долю replay.
- Для отбора F03 используется отдельная процедурная validation из 128 карт, по четыре попытки на карту. Hard validation объединяет 64 карты из двух сложных категорий.
- Публичные экспертные карты не участвуют в score, PPO или генерации. Ранние baseline и часть исторических запусков записывали expert dev для мониторинга. Это ограничение протокола раскрыто в отчёте.
- Основная оценка проводится на восьми expert dev уровнях по десять попыток на политику. Закрытую оценку на секретных уровнях выполняют организаторы.

Под «интервалом 17» понимается `checkpoint_save_interval=17`. При `eval_freq=250` это сохранение каждые 4 250 раундов. Финальные политики обеих полных серий сохранены на 30 000 раундах, в `models/119/default`.

## Установка

Команды рассчитаны на Linux или WSL с NVIDIA GPU и совместимым драйвером. В проверенной среде использовался Python 3.11.18. Все команды ниже выполняются из корня репозитория в активированной среде.

```bash
python3.11 -m venv .venv
source .venv/bin/activate

python -m pip install \
  'jax[cuda12]==0.4.30' flax==0.8.5 chex==0.1.86 optax==0.2.3 \
  distrax==0.1.5 gymnax==0.0.8 orbax-checkpoint==0.5.3 \
  numpy==1.26.4 wandb==0.31.0 pillow imageio
python -m pip install --no-deps -e .

python -c 'import jax; print(jax.__version__); print(jax.devices())'
```

Снимок основных версий кампании сохранён в `reports/pace_v2/environment.json`. В исходной инструкции задания рекомендован W&B 0.17.5, в локальной кампании использовался 0.31.0. `pyproject.toml` содержит широкие ограничения, поэтому для описанных экспериментов версии задаются явно.

## Обучение PACE v2

Запуск текущей реализации F03 на трёх seeds с интервалом 17

```bash
set -euo pipefail
source .venv/bin/activate

export PYTHONDONTWRITEBYTECODE=1
export JAX_PLATFORMS=cuda,cpu
export CUDA_VISIBLE_DEVICES=0
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export WANDB_MODE=disabled

series="$(date +%Y%m%d-%H%M%S)"
for seed in 0 1 2; do
  python -u -B examples/maze_plr.py \
    --seed "$seed" \
    --run_name "pace-v2-f03-s${seed}-${series}" \
    --use_accel \
    --score_function pace_adaptive_floor \
    --pace_quantile 0.75 \
    --pace_floor_weight 0.30 \
    --pace_threshold_ema 0.95 \
    --pace_shape 1.0 \
    --pace_warmup_fraction 0.0 \
    --num_updates 30000 \
    --stop_after_updates 30000 \
    --eval_freq 250 \
    --checkpoint_save_interval 17 \
    --pace_validation_freq 1000 \
    --pace_validation_file "$PWD/reports/pace_v2/validation.npz"
done
```

В цикле записываются `teacher_metrics.jsonl`, конфиг и checkpoint в `checkpoints/<run_name>/<seed>/`. Validation рассчитывается раз в 1 000 раундов. Первое выполнение включает JAX-компиляцию.

Исторические полные серии выполнялись из зафиксированного снимка `reports/pace_v2/source/`. Снимок включён в репозиторий. Для воспроизведения этого варианта используется следующий префикс запуска

```bash
PYTHONPATH="$PWD/reports/pace_v2/source/src" \
  python reports/pace_v2/source/examples/maze_plr.py --help
```

При обучении тем же способом передаются флаги F03 из полного примера выше. Манифест снимка находится в `reports/pace_v2/source/manifest.json`. Контрольные суммы исходников проверяются вместе с комплектом результатов. Первоначальная серия использовала `WANDB_MODE=disabled`, новая полная серия — `offline`. Эти различия сохранены в описании запусков. Одинаковый seed в проведённых повторах не обеспечил побитово одинаковое обучение.

### Короткая проверка

Для проверки выполнения можно использовать те же флаги, заменив имя запуска и `--stop_after_updates 30000` на `--stop_after_updates 1000`. Значение `--num_updates 30000` сохраняется, чтобы расписание learning rate соответствовало полному эксперименту. Такой запуск даёт 8 192 000 обучающих шагов среды. На последнем шаге принудительно сохраняется checkpoint 3.

Для завершённой абляции F07 использовались `--pace_floor_weight 0.0` и `--stop_after_updates 5000` при остальных параметрах F03 и расписании на 30 000. Новый F07 имеет интервал 17, прежние 5k-абляции — 4.

## Baseline

Ниже приведены команды seed 0. Для полной серии они повторяются с seeds 1 и 2 и уникальными именами запусков.

```bash
python examples/maze_dr.py \
  --seed 0 --run_name dr-s0-new \
  --num_updates 30000 --checkpoint_save_interval 17

python examples/maze_plr.py \
  --seed 0 --run_name plr-s0-new \
  --score_function MaxMC --no-exploratory_grad_updates \
  --num_updates 30000 --checkpoint_save_interval 17

python examples/maze_plr.py \
  --seed 0 --run_name accel-s0-new \
  --use_accel --score_function MaxMC --no-exploratory_grad_updates \
  --num_updates 30000 --checkpoint_save_interval 17
```

У всех методов совпадает бюджет среды. У DR за полный прогон 150 000 шагов Adam. У PLR⊥ по seeds 0/1/2 — 119 350 / 119 765 / 119 690. У ACCEL и обеих полных серий PACE — 66 405 / 66 615 / 66 455. Время выполнения зависит также от GPU, расчёта score, мониторинга и сохранения.

## Оценка сохранённой политики

Пример для новой полной серии PACE v2, seed 0

```bash
set -euo pipefail
checkpoint="$PWD/checkpoints/pace-v2-f03-ckpt17-s0-20261130-144009/0"
output="$PWD/results/pace-v2-ckpt17-eval-$(date +%Y%m%d-%H%M%S)/seed-0"

WANDB_MODE=disabled python -B examples/maze_plr.py \
  --mode eval \
  --seed 0 \
  --checkpoint_directory "$checkpoint" \
  --checkpoint_to_eval 119 \
  --eval_num_attempts 10 \
  --eval_levels SixteenRooms SixteenRooms2 Labyrinth LabyrinthFlipped \
    Labyrinth2 StandardMaze StandardMaze2 StandardMaze3 \
  --pace_eval_output "$output"

python - "$output/results.npz" <<'PY'
import sys
import numpy as np

with np.load(sys.argv[1], allow_pickle=False) as data:
    solved = data['cum_rewards'] > 0
    assert solved.shape == (10, 8)
    print(f'Mean solve rate: {solved.mean():.2%}')
    print(f'Successful episodes: {solved.sum()}/{solved.size}')
    for level, rate in zip(data['levels'], solved.mean(axis=0)):
        print(f'{level}: {rate:.0%}')
PY
```

Для seeds 1 и 2 меняются каталог checkpoint, аргумент `--seed` и выходной каталог. ACCEL и PLR⊥ оцениваются тем же скриптом. Для DR используется `examples/maze_dr.py --mode eval` с соответствующим каталогом и checkpoint 119. DR-evaluator сохраняет NPZ по пути checkpoint с заменой `checkpoints` на `results`, без флага `--pace_eval_output`.

Ключ финального evaluator фиксирован в коде через `PRNGKey(10000)`. Оценка использует выборку действий из политики. Для отдельной CPU-проверки можно задать `JAX_PLATFORMS=cpu`. В проверенных эпизодах CPU/GPU результаты иногда различались на одну попытку, поэтому устройство оценки должно фиксироваться вместе с числом успешных эпизодов.

## Проверенные результаты

Полный бюджет, публичный expert dev, по 80 эпизодов на политику. Среднее и выборочное SD вычислены по трём seeds.

| Метод | Seed 0, % | Seed 1, % | Seed 2, % | Среднее, % | SD, п.п. |
|---|---:|---:|---:|---:|---:|
| DR | 31,25 | 61,25 | 51,25 | 47,92 | 15,28 |
| PLR⊥ | 47,50 | 42,50 | 45,00 | 45,00 | 2,50 |
| ACCEL | 40,00 | 52,50 | 73,75 | 55,42 | 17,06 |
| Исходный PACE-ACCEL | 38,75 | 38,75 | 31,25 | 36,25 | 4,33 |
| PACE v2, интервал 4 | 63,75 | 50,00 | 50,00 | 54,58 | 7,94 |
| PACE v2, интервал 17 | 30,00 | 50,00 | 35,00 | 38,33 | 10,41 |

Интервал 4 остался в первой полной серии по невнимательности при переносе исследовательского конфига. После обнаружения ошибки выполнены три новых полных прогона с интервалом 17. Ранний результат не воспроизвёлся. Обе серии раскрыты в отчёте. Причинное влияние частоты сохранения не установлено, а одинаковые budgets и конфиги не исключают численных расхождений GPU-вычислений.

На короткой проверке 1 000 раундов средняя procedural validation составила 51,37% для ранней серии, 51,63% для новой полной серии на том же срезе и 51,11% для дополнительных повторов. Завершённый F07 без Floor на 5 000 раундах дал **64,45% validation** и **34,38% hard validation**. F03 на том же бюджете дал 67,77% и 42,97%, при другом времени запуска и интервале сохранения.

В 240 экспертных эпизодах новой полной серии медианная доля повторных приходов в знакомые клетки составила 70,00% при неуспехе и 33,32% при успехе. Это описательная диагностика. Группы различаются по картам и длинам эпизодов, причинная связь с Teacher не установлена.

Ориентиры организаторов приведены отдельно в задании — DR 58 ± 16%, PLR⊥ 44 ± 8%, ACCEL 67 ± 12%. Таблица выше содержит собственные измерения.

## Финальные checkpoint

Для сдачи выбрана полная серия PACE v2 с интервалом 17 и собственные прогоны ACCEL. В каждой строке проверено наличие `models/119/default` и `config.json`.

| Метод | Seed | Каталог |
|---|---:|---|
| PACE v2 · 17 | 0 | `checkpoints/pace-v2-f03-ckpt17-s0-20261130-144009/0` |
| PACE v2 · 17 | 1 | `checkpoints/pace-v2-f03-ckpt17-s1-20261130-144009/1` |
| PACE v2 · 17 | 2 | `checkpoints/pace-v2-f03-ckpt17-s2-20261130-144009/2` |
| ACCEL | 0 | `checkpoints/accel-s0/0` |
| ACCEL | 1 | `checkpoints/accel-s1/1` |
| ACCEL | 2 | `checkpoints/accel-s2-20261126-024609/2` |

Исторические политики с интервалом 4 находятся в `checkpoints/pace-v2-f03-full{seed}-a1/{seed}`. Они сохранены для анализа воспроизводимости.

### Отчёт и прохождения лабиринтов

В корне репозитория находится [Отчёт.pdf](Отчёт.pdf). В нём приведены описание PACE v2, абляции F01–F07, обе полные серии с интервалами 4 и 17, сравнение с baseline, диагностика воспроизводимости и анализ зацикливания агента.

Каталог [policy-videos](policy-videos/) содержит 24 GIF-анимации — по восемь лабиринтов для каждой новой финальной политики PACE v2 с интервалом 17. Показана первая попытка из сохранённой оценки на каждой карте. Успешные эпизоды специально не отбирались. Красный треугольник обозначает агента и направление взгляда, зелёная клетка — цель, светлая область — поле наблюдения.

| Лабиринт | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|
| SixteenRooms | [Неуспех, 250 шагов](policy-videos/seed-0-SixteenRooms-attempt-0.gif) | [Успех, 91 шагов](policy-videos/seed-1-SixteenRooms-attempt-0.gif) | [Успех, 62 шагов](policy-videos/seed-2-SixteenRooms-attempt-0.gif) |
| SixteenRooms2 | [Успех, 134 шагов](policy-videos/seed-0-SixteenRooms2-attempt-0.gif) | [Неуспех, 250 шагов](policy-videos/seed-1-SixteenRooms2-attempt-0.gif) | [Неуспех, 250 шагов](policy-videos/seed-2-SixteenRooms2-attempt-0.gif) |
| Labyrinth | [Успех, 223 шагов](policy-videos/seed-0-Labyrinth-attempt-0.gif) | [Успех, 139 шагов](policy-videos/seed-1-Labyrinth-attempt-0.gif) | [Успех, 171 шагов](policy-videos/seed-2-Labyrinth-attempt-0.gif) |
| LabyrinthFlipped | [Неуспех, 250 шагов](policy-videos/seed-0-LabyrinthFlipped-attempt-0.gif) | [Неуспех, 250 шагов](policy-videos/seed-1-LabyrinthFlipped-attempt-0.gif) | [Успех, 209 шагов](policy-videos/seed-2-LabyrinthFlipped-attempt-0.gif) |
| Labyrinth2 | [Неуспех, 250 шагов](policy-videos/seed-0-Labyrinth2-attempt-0.gif) | [Неуспех, 250 шагов](policy-videos/seed-1-Labyrinth2-attempt-0.gif) | [Неуспех, 250 шагов](policy-videos/seed-2-Labyrinth2-attempt-0.gif) |
| StandardMaze | [Неуспех, 250 шагов](policy-videos/seed-0-StandardMaze-attempt-0.gif) | [Успех, 228 шагов](policy-videos/seed-1-StandardMaze-attempt-0.gif) | [Неуспех, 250 шагов](policy-videos/seed-2-StandardMaze-attempt-0.gif) |
| StandardMaze2 | [Неуспех, 250 шагов](policy-videos/seed-0-StandardMaze2-attempt-0.gif) | [Успех, 143 шагов](policy-videos/seed-1-StandardMaze2-attempt-0.gif) | [Неуспех, 250 шагов](policy-videos/seed-2-StandardMaze2-attempt-0.gif) |
| StandardMaze3 | [Неуспех, 250 шагов](policy-videos/seed-0-StandardMaze3-attempt-0.gif) | [Успех, 219 шагов](policy-videos/seed-1-StandardMaze3-attempt-0.gif) | [Неуспех, 250 шагов](policy-videos/seed-2-StandardMaze3-attempt-0.gif) |

Файлы с данными просмотра

- [manifest.json](policy-videos/manifest.json) — seed, карта, номер попытки, длина эпизода и факт успеха для каждой анимации.
- [trajectory_diagnostics.csv](policy-videos/trajectory_diagnostics.csv) — перемещения, повороты, повторные приходы и число посещённых клеток во всех 240 эпизодах новой полной серии.

Анимации получены из записанных состояний среды. В диагностике последний переход не учитывается, поскольку evaluator сохраняет состояние до шага. Доля повторных приходов описывает поведение агента, а причинная связь с градиентным score отдельно не измерялась.

### Данные и исходники отчёта

[Комплект результатов](research_results/submission/README.md) содержит первичные evaluation NPZ и конфиги всех 18 политик, проверенные таблицы, исходник `main.typ`, библиографию и графики. [runs.csv](research_results/submission/runs.csv) связывает методы и seeds с переносимыми путями к данным. [Сводная статистика](research_results/submission/tables/two_series_statistics.csv) соответствует таблице выше.

Проверка сохранённых результатов выполняется без GPU в среде с NumPy

```bash
python research_results/submission/verify_results.py
```

Скрипт проверяет контрольные суммы, пересчитывает solve rate из 18 NPZ, среднее и выборочное SD, сверяет бюджет и конфиги. Также проверяются снимок кода и состав девяти финальных checkpoint ACCEL и обеих серий PACE v2. Исходные таблицы сохраняют исторические пути и состояние Git на момент аудита. Для доступа к первичным данным используются пути из `runs.csv`.

Сборка PDF из включённых исходников, с установленными Typst и Arial

```bash
typst compile research_results/submission/main.typ research_results/submission/report-rebuilt.pdf
```

`.gitignore` допускает конфиги и полные `models/119/default` трёх новых политик PACE v2 с интервалом 17, трёх ранних политик с интервалом 4 и трёх ACCEL. Промежуточные checkpoint остаются локальными. Зафиксированный снимок `reports/pace_v2/source/` также включён в комплект. Эти файлы необходимо добавить в ближайший коммит вместе с отчётом и анимациями.

В `research_results/results_summary.csv` хранится историческая сводка baseline и исходного PACE-ACCEL.

## Структура кода

| Путь | Назначение |
|---|---|
| `examples/maze_plr.py` | PLR⊥, ACCEL и подключение экспериментальных Teacher |
| `examples/maze_dr.py` | Domain Randomization |
| `src/jaxued/pace_score.py` | Квадрат нормы градиента actor loss на уровень |
| `src/jaxued/pace_adaptive.py` | Квантиль, EMA порога, Floor и переоценка буфера |
| `src/jaxued/level_sampler.py` | Вставка уровней и приоритетная выборка |
| `src/jaxued/pace_validation.py` | Процедурная validation и диагностика буфера |
| `src/jaxued/mutation_checkpoint.py` | Состояние checkpoint и runner PRNG для продолжения |
| `reports/pace_v2/validation.npz` | Фиксированный процедурный набор |
| `reports/pace_v2/results.csv` | Историческая очередь исследования F03 |
| [Отчёт.pdf](Отчёт.pdf) | Итоговый исследовательский отчёт |
| [policy-videos/](policy-videos/) | 24 анимации, манифест и диагностика 240 эпизодов |
| `tests/test_pace_score.py`, `tests/test_pace_adaptive.py` | Проверки градиентного score и адаптивных приоритетов |

## Проверки

```bash
python -m pip install pytest
JAX_PLATFORMS=cpu PYTHONDONTWRITEBYTECODE=1 \
  python -B -m pytest -q tests/test_pace_score.py tests/test_pace_adaptive.py
```

Эти тесты проверяют механику score. Результаты качества основаны на полных экспериментах и сохранённых evaluation NPZ. Исследование выполнялось на локальном ПК с RTX 4060 8 ГиБ, в Google Colab и Kaggle с T4. Обе сравниваемые полные серии PACE v2 запускались локально в WSL.

## Источники и лицензия

Решение основано на библиотеке JaxUED. Идея градиентного сигнала заимствована из PACE, адаптивное преобразование с Floor исследуется в данном проекте. Ссылки на работы приведены в соответствующих разделах отчёта.

- [Исходный JaxUED](https://github.com/DramaCow/jaxued), [статья](https://arxiv.org/abs/2403.13091), [документация](https://dramacow.github.io/jaxued/).
- [PACE — Parameter Change for Unsupervised Environment Design](https://proceedings.mlr.press/v306/yuan26o.html).
- [PLR⊥ — Replay-Guided Adversarial Environment Design](https://arxiv.org/abs/2110.02439).
- [ACCEL — Evolving Curricula with Regret-Based Environment Design](https://arxiv.org/abs/2203.01302).
- [SFL — No Regrets](https://arxiv.org/abs/2408.15099).

Лицензия базового проекта — Apache-2.0. Текст лицензии сохранён в `LICENSE`.
