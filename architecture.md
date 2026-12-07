# LightSem — от песни к танцу и свету

Актуальный код на 2 декабря 2026 года. Обычный `render` использует **V13**, если не указан `--baseline`. **RNG-free V3** — отдельный чекпойнт с усиленным обучением жестов. Он использовался в сравнении справа, V2 — слева. [Обычная конфигурация](configs/dance/fixed_c.json) · [Конфигурация RNG-free V3](runs/20261202_song_only_gestures/gestures/config.json) · [Сравнение V2 и V3](docs/research/2026-12-02-song-only/GESTURES.md)

## С чего начать читать код

| Что нужно найти | Файл и функция |
| --- | --- |
| Точка входа `render` | [`lightsem/cli.py`](lightsem/cli.py#L165) → [`do_render`](lightsem/dance/cli.py#L51) |
| Проверка и подготовка признаков из WAV | [`music_input`](lightsem/dance/pipeline.py#L169) → [`AudioAnalyzer.extract`](lightsem/experiments/dynamic_dance/audio.py#L571) |
| Где выбирается модель тела | [`native_body`](lightsem/dance/pipeline.py#L274) |
| Прямой проход RNG-free | [`SongOnlyMotion.forward`](lightsem/dance/song_only.py#L63) |
| **Функция потерь, которой переобучали V3** | [`kinetic_terms`](scripts/motion/train_song_only_gestures.py#L44), [сумма потерь в цикле обучения](scripts/motion/train_song_only_gestures.py#L146-L153) |
| Старая функция потерь RNG-free и физический штраф | [`loss_terms`](scripts/motion/train_song_only.py#L110), [`physical_loss`](scripts/motion/refine_song_only.py#L22) |
| Сохранение и допуск тела до маппера | [`generate`](lightsem/dance/pipeline.py#L484), [`raw_gate`](lightsem/dance/raw_safety.py#L15) |
| Как суставы превращаются в команды свету | [`map_lights`](lightsem/dance/lighting.py#L318) → [`compile_world`](lightsem/experiments/dynamic_dance_combo/campaign.py#L139) |
| Что отрисовывает видео | [`render_video`](lightsem/dance/render.py#L33) |

## 1. Как из песни получаются признаки

Обучение и инференс используют один контракт признаков. В обучении готовые массивы привязаны к исходному WAV и записи танцора. При инференсе `music_input` находит проверенный кеш по SHA-256 исходного файла или получает признаки через отдельный процесс. Хеши, версия экстрактора, временная сетка и покрытие полной песни проверяются до передачи модели. [Загрузка и проверка входа](lightsem/dance/pipeline.py#L169) · [CLI экстрактора](lightsem/dance/extract.py#L8)

| Поток | Размер на кадр | Как получен |
| --- | ---: | --- |
| Base92 | 92 | 64 mel-канала и 28 скалярных аудиопризнаков. `extract_bus` выдаёт исходную сетку 40 Гц, кеш сохраняет также `x30` и `time30`. [Код](lightsem/experiments/dynamic_dance/audio.py#L487) |
| MuQ | 1024 | Замороженный `OpenMuQ/MuQ-large-msd-iter`, слой 9, 25 Гц. Для покадрового входа интерполируется на 30 Гц. Для классификатора стиля V13 используется исходная сетка 25 Гц. [Извлечение](lightsem/experiments/dynamic_dance/audio.py#L620) · [Вход V13](lightsem/dance/pipeline.py#L243) |
| Источники и микс | 20 | 16 измерений по четырём stem HTDemucs и 4 признака микса. [Код](lightsem/experiments/dynamic_dance/audio.py#L624) |
| Ритм и структура | 17 | BeatThis даёт удары и начала тактов, All-In-One даёт секции. На кадр идут 6 расстояний до соседних событий и 11 индикаторов секций. [Сборка](lightsem/experiments/dynamic_dance/audio.py#L169) |
| Стереоконтекст | 128 | Замороженные SpaIn и oBSRNN. Выход oBSRNN переведён с 40 на сетку SpaIn 30 Гц, затем потоки объединены. [Экстрактор](lightsem/dance/extract_stereo_context.py#L141) |

В коде `extra` — это 1061 канал (`1024 + 20 + 17`). Покадровый вход RNG-free — `92 + 1061 + 128 = 1281` канал на исходных 30 Гц. В V13 Base92, `extra` и стереоконтекст передаются раздельно, а часть признаков агрегируется для планировщика на 2 Гц. Нормировки входят в чекпойнт. [Схема признаков](lightsem/experiments/dynamic_dance/audio.py#L169) · [Сборка входа V13](lightsem/dance/pipeline.py#L287) · [Сборка входа RNG-free](lightsem/dance/song_only.py#L92)

## 2. Как обучен генератор танца

```mermaid
flowchart LR
    W["Исходная песня"] --> A["Проверенные аудиопризнаки, 30 Гц"]
    D["Запись танцора FineDance"] --> M["Целевая траектория native139"]
    A --> N["Генератор движения"]
    N --> P["Предсказание native139"]
    M --> L["Ошибка движения и жестов"]
    P --> L
    R["Контрольная траектория C на той же песне"] --> S["Физический штраф"]
    P --> S
    L --> B["Обновление весов"]
    S --> B
```

Схема показывает обучение RNG-free. В V13 та же постановка с данными и контрольным телом дополнена flow matching и целью по стилю.

### C и V13, основа текущего дефолта

Семейство C наследует нативный генератор D7. Для FineDance используются настоящие парные 3D-траектории. Для Just Dance используются проекции 2D с масками наблюдения и отдельными физическими ограничениями. Flow matching учит предсказывать скорость перехода от случайного состояния `z` к нормированной целевой траектории `y`. На шаге обучения модели подают `(1−t)z + ty` и целевое приращение `y−z`. В нативном C есть собственные цели планировщика и физические потери. [Оригинальная архитектура C](docs/research/2026-10-05-native-dynamics/ARCHITECTURE.md) · [Flow matching](lightsem/experiments/dynamic_dance/learning.py#L245) · [Физические и 2D-потери](lightsem/experiments/native_repair/training.py#L17)

V13 замораживает восстановленный C и обучает добавку к его векторному полю. Из MuQ по полной песне строятся веса четырёх стилей движения. На FineDance добавка учится по flow matching на вращениях, наблюдаемому движению танцора, статистике стиля и физическим проверкам полного прохода. При контроле подменяется стиль, а локальные аудиопризнаки и шум совпадают. [Потери V13](scripts/motion/train_native_repertoire.py#L142) · [Аудиоклассификатор и добавка к полю](lightsem/experiments/native_dynamics/repertoire_field.py#L10) · [Квитанция обучения](runs/20261127_repertoire_v13/fit_v2/FIT.json)

Исторический скрипт обучения V13 вызывает `load_config()` для исходных весов. Его протокол закрепляет старый C, а текущий вызов без аргументов загружает V13. Для повторения исторического запуска нужен конфиг родителя из того протокола. [Проверка родителя в тренере](scripts/motion/train_native_repertoire.py#L323) · [Сохранённый конфиг C](configs/dance/fixed_c_pre_v13_20261127.json)

### RNG-free, ветка «только песня»

В источнике FineDance записи содержат параметры движения SMPL. `prepare_native` приводит их к 22 суставам канонического скелета и записывает параметры `native139` и 3D-координаты на 30 Гц. Кеш TRAIN соединяет движение и признаки на их общей исходной шкале. Тренер проверяет хеши записи, выровненных признаков и стереоконтекста, а затем читает `features` записи как целевой `native139`. [Подготовка пары](scripts/motion/prepare_finedance_full_fit_20261008.py#L16) · [Преобразование движения](lightsem/experiments/motion_study/geometry.py#L95) · [Загрузчик пары](scripts/motion/train_song_only.py#L49)

Все четыре стадии использовали 109 исходных групп FineDance TRAIN и seed обучения 0. Нормировки первого обучения вычисляются только на TRAIN. Тренер берёт окна из записи и кеша признаков на одних и тех же кадрах, с контекстом полной песни. В продолжениях используются также полные записи. Сохранённое тело C служит физическим эталоном при обучении и проверке, а вход генератора состоит из признаков песни. 30 проверочных композиций выделены отдельно. [Сплит и кеши](scripts/motion/train_song_only.py#L37) · [Сборка батча V3](scripts/motion/train_song_only_gestures.py#L116) · [FIT первой модели](runs/20261202_song_only/fit/FIT.json)

| Стадия | Шаги | Что оптимизируется |
| --- | ---: | --- |
| V1 | 1 800 | Нативные координаты, положение суставов, движения на нескольких временных лагах, профиль скорости, размах, контакт стоп и периодический физический штраф. [Функция потерь](scripts/motion/train_song_only.py#L110) · [Шаг оптимизации](scripts/motion/train_song_only.py#L185) |
| V2 | +900 | Цели V1 плюс физический штраф за скольжение опорной стопы, быстрые колебания таза и суставов, потерю активности. [Физический штраф](scripts/motion/refine_song_only.py#L22) · [Сумма](scripts/motion/refine_song_only.py#L113) |
| V3 / жесты | +1 080 | Цели V2 плюс поворот отдельных суставов, размах жестов в системе таза и продолжение направленного движения. Парный контроль идёт с тех же весов V2 по тому же расписанию, с прежней целью. [Новые слагаемые](scripts/motion/train_song_only_gestures.py#L44) · [Контроль и целевая версия](scripts/motion/train_song_only_gestures.py#L146-L153) |
| V4 / пики | +600 | Продолжение V3 с дополнительным штрафом за одиночные пики скоростей, ускорений и рывков в исходных координатах. В проверке снова прошли 28 из 30 записей, появился новый резкий поворот плеча. В роликах показана V3. [Штраф за пики](scripts/motion/train_song_only_peaks.py#L23) · [Результат](runs/20261202_song_only_gestures_peaks/ARTICULATION.json) |

**Искомый loss V3** в итоговой форме:

```text
loss = supervised + 5*safety
     + 1.6*angular + 1.4*pelvis_local_displacement + 0.65*continuity
```

`geometry` снимает перенос и поворот таза с положения конечностей. `kinetic_terms` сравнивает размах предсказанных и реальных жестов с лагом примерно 0,4–2 с. В loss измеряются среднее и верхний квантиль размаха отдельно по суставам, а `continuity` сравнивает продолжение жеста в одном направлении. Приращения считаются на локально усреднённых окнах **внутри loss**. Проверка и инференс используют сырое тело. [Перевод в систему таза](scripts/motion/train_song_only_gestures.py#L28) · [Три слагаемых](scripts/motion/train_song_only_gestures.py#L44) · [Строка, где они добавляются к loss](scripts/motion/train_song_only_gestures.py#L151)

Измеренный эффект V3 — медианный локтевой поворот за секунду 41,8° против 17,3° у парного контроля. Физический допуск прошли 28/30 проверочных записей и обе полные демопесни. Преимущество по музыкальным фразам пока не подтверждено. [Таблица экспериментов и видео](docs/research/2026-12-02-song-only/GESTURES.md)

## 3. Инференс от WAV до тела

```mermaid
flowchart LR
    W["Полная песня WAV"] --> F["Base92, MuQ, HTDemucs, BeatThis, All-In-One, stereo"]
    F --> V["V13: планировщик, стиль и 32 шага нативного flow"]
    F --> S["RNG-free: temporal network и кубический декодер"]
    N["V13 draw seed 7001"] --> V
    V --> B["native139 и 22 сустава на 30 Гц"]
    S --> B
    B --> G["Сохранить source/body.npz и проверить сырой выход"]
    G --> D["Траектория для маппера; D4/D6 при явном выборе"]
    D --> I["Mapper 01 и DMX на 40 Гц"]
    W --> C["P2 цвет и LUFS"]
    C --> I
    I --> J["Выданные universes и patch"]
    J --> K["Декодировать фактическое состояние приборов"]
    D --> L["3D-тело, свет, графики и исходная песня"]
    K --> L
```

- **V13** считает план на 2 Гц и совмещает 48 динамических и 32 непрерывных признака движения с локальным аудио и стереоконтекстом. Отдельная добавка V13 получает веса стилей из MuQ. Тело получается за 32 шага интегрирования из шумового поля. Дефолтный `draw_seed` равен 7001, начальный шум может быть одинаковым на общем участке разных песен. [Планировщик](lightsem/experiments/native_dynamics/model.py#L92) · [Генерация с шумом](lightsem/dance/pipeline.py#L302) · [Интегратор](lightsem/experiments/native_dynamics/model.py#L450)
- **RNG-free V1–V4** используют один класс `SongOnlyMotion`. Из каждой тройки кадров берётся локальный аудиовход, из полного трека — среднее и стандартное отклонение признаков. Девять временных блоков предсказывают точки кубического сплайна, который вычисляет нативные параметры на 30 Гц внутри модели. При инференсе нет случайного стартового состояния, `--seed` для этой ветки отклоняется. [Модель](lightsem/dance/song_only.py#L46) · [Выбор ветки](lightsem/dance/pipeline.py#L274)
- **Общий формат тела** — горизонтальные скорости таза `vx,vz`, высота таза, `22 × 6` параметров вращений, четыре оценки контакта. Прямая кинематика даёт `world[T,22,3]` в метрах. Сырые `native[T,139]`, `world`, время и контакты записываются до маппера. Допуск проверяет конечность, активность, скорость, ускорение, рывок, пики, устойчивость опоры и скольжение. [Геометрия](lightsem/experiments/motion_study/geometry.py#L65) · [Запись и допуск](lightsem/dance/pipeline.py#L484) · [Пороговые проверки](lightsem/dance/raw_safety.py#L15)
- **D4/D6** включаются отдельно. D4 перестраивает фрагменты собственной траектории, D6 меняет её временную шкалу от отдельного аудиопланировщика. В сравнениях RNG-free оба отключены. [Модификаторы](lightsem/dance/pipeline.py#L441)

## 4. От тела до света и видео

1. **Мэппинг движения.** После допуска тела геометрия пересэмплируется на 40 Гц. `mapper 01` переводит назначенные сегменты тела в координаты целей, `distributed_gain` — часть фиксированной геометрии рига. По умолчанию в риге 8 движущихся лучей, 5 имитируемых лазеров и 50 лампочек. [Точка входа](lightsem/dance/lighting.py#L318) · [Расчёт целей и упаковка](lightsem/experiments/dynamic_dance_combo/campaign.py#L139)
2. **Цвет и яркость.** P2 — отдельный ранее обученный Rich96 для выбора палитры. Его вход связан с той же песней, палитра работает в двух пространственных группах. Активный конфиг использует эти цвета в поле OKLab. Диммер берёт полную кривую LUFS и поправку по движению тела. [Конфиг P2](configs/light_layers/baseline.json) · [Потери модели цвета](lightsem/model/light_layers/training.py#L800) · [Кеш P2](lightsem/dance/lighting.py#L291) · [Яркость](lightsem/experiments/dynamic_dance_combo/brightness.py#L157)
3. **SSL.** Отдельная модель обучалась на подготовленных рядах аудио, тела и света с маскированием и прогнозом латентного состояния. При обычном рендере V13 замороженная модель и сохранённый ridge-readout вносят ограниченную поправку pan/tilt движущихся головок после маппера. Эта стадия получает готовое тело. Для RNG-free конфиг задаёт `ssl_light.enabled=false`. Для V13 её можно отключить `--no-ssl-light`. [Обучение SSL](scripts/experiments/train_body_light_ssl.py) · [Потери SSL](lightsem/experiments/body_light_ssl/losses.py#L41) · [Применение поправки](lightsem/experiments/body_light_ssl/adapter.py#L279)
4. **Выдача и показ.** `compile_intent` кодирует DMX-байты по patch. Затем `decode` читает фактически записанные pan/tilt, RGB и dimmer. Перед видео проверяются неизменность углов при замороженном теле, отклик назначенной конечности и дубликаты потоков. Рендер показывает 3D-тело, фактическое состояние света и графики. `--start` и `--duration` обрезают просмотр после обработки полной песни. [DMX и обратное декодирование](lightsem/conductor/body_transfer.py#L173) · [Проверка источника движения](lightsem/dance/lighting.py#L155) · [Рендер](lightsem/dance/render.py#L33)

## 5. Как запустить и где искать результат

```bash
# Текущий дефолт, V13 с SSL.
bash run_torch.sh -m lightsem.cli render \
  --wav ~/shpongle.wav --audio-device cpu --out ~/shpongle-v13.mp4

# Отдельный RNG-free V3, SSL выключен.
bash run_torch.sh -m lightsem.cli render \
  --wav ~/shpongle.wav \
  --baseline runs/20261202_song_only_gestures/gestures/config.json \
  --audio-device cpu --no-ssl-light --out ~/shpongle-v3.mp4
```

В каталоге `<имя>_run/` рядом с MP4 находятся `source/body.npz` и `GENERATION.json` для сырого тела и происхождения входов, `body.npz` и `plan.npz` для тела и выбранной временной шкалы, `lights.npz`, `patch.json` и `LIGHTING.json` для фактического DMX, `RAW_TRACE.npz` и `RENDER.json` для графиков и проверки видео. Команда `dance` заканчивает работу до этапа света и видео. `--audio-device cpu` задаёт устройство расчёта аудиопризнаков и P2. [Аргументы CLI](lightsem/dance/cli.py#L8) · [Сохранение тела](lightsem/dance/pipeline.py#L484) · [Сохранение света](lightsem/dance/lighting.py#L423)

Тренеры RNG-free запускаются через `bash run_torch.sh`. У V1 входом служит `--lock`, у V2/V3/V4 — `--stage` с сохранённым `LOCK.json` и `PROTOCOL.json`. Для V3 варианты `--arm gestures` и `--arm control` меняют только добавку к функции потерь. Заготовленный кеш обучения находится в `/dev/shm`, а готовые веса, квитанции и видео лежат в `runs/`, который исключён из Git. [Флаги тренера V3](scripts/motion/train_song_only_gestures.py#L181) · [Протокол](runs/20261202_song_only_gestures/PROTOCOL.json)

```bash
# Повтор обучения V3 с тем же родителем и зафиксированными входами, в новый каталог.
bash run_torch.sh scripts/motion/train_song_only_gestures.py \
  --stage runs/20261202_song_only_gestures --arm gestures --out runs/v3-gesture-repeat
```

## История архитектуры

[ARCHITECTURE.md](ARCHITECTURE.md) фиксирует октябрьский baseline и историю основных подсистем. [Прежняя версия architecture.md](https://github.com/AntonIXO/lightsem/blob/dee5d92fb62f790a2a6b8435d6dfda96bd5f33f5/architecture.md) описывает отдельные исследования прямых моделей audio-to-light и их реестры BeatSaver, RPMC-L2 и Roskilde. В показанном выше CLI движение приборов выведено из тела, а ветки прямого обучения света остаются отдельными экспериментами.
