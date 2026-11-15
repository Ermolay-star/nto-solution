# Решение участника

Перед началом работы прочитайте [условие задачи](docs/Доставка%20грузов%20в%20городском%20пространстве%20роботом%20с%20дифференциальной%20платформой.md).

Это стартовый пример на ROS 2 Jazzy. Контейнер собирает пакет из `src/` и запускает `solution.launch.py`. Два Python-узла показывают подписки на интерфейсы симулятора, action-серверы и публикацию выходных данных.

Перед запуском решения прочитайте [инструкцию по запуску симулятора в README `public/world`](https://gitlab.com/lab_449/nto/ii-stage-26-27/public/world/-/blob/main/README.md) и запустите мир по ней.

## Запуск по шагам

Нужны Git, [GitLab CLI (`glab`)](https://docs.gitlab.com/cli/), Docker и Docker Compose. Участник обязан сделать **fork** этого репозитория в своём GitLab. Обычная команда `git clone` не создаёт fork; для этого в терминале используется `glab`.

### 1. Создайте fork и скачайте оба репозитория

Один раз войдите в GitLab через `glab`, затем выполните:

```bash
glab auth login
mkdir nto-task
cd nto-task
git clone https://gitlab.com/lab_449/nto/ii-stage-26-27/public/world.git world
glab repo fork lab_449/nto/ii-stage-26-27/public/solution --clone
```

Последняя команда создаёт fork в вашем аккаунте и клонирует его в папку `solution`. Проверьте, что `origin` указывает на **ваш** fork:

```bash
cd solution
git remote -v
cp .env.example .env
```

Если ваш UID или GID отличается от `1000`, укажите свои значения `LOCAL_UID` и `LOCAL_GID` в `.env` (их покажут команды `id -u` и `id -g`).

### 2. Запустите мир

Сначала откройте [README `public/world`](https://gitlab.com/lab_449/nto/ii-stage-26-27/public/world/-/blob/main/README.md): там описаны вход в реестр образов и варианты запуска. Затем запустите мир с GUI:

```bash
cd ../world
docker compose --env-file .env.gui up -d
docker compose --env-file .env.gui logs -f sim
```

Дождитесь строки `Episode ready`. Нажмите `Ctrl+C`, чтобы выйти из просмотра журнала: симулятор продолжит работать.

### 3. Запустите решение

```bash
cd ../solution
docker compose up --build -d
docker compose logs -f solution
```

Сервис `workspace_builder` собирает ROS-пакет перед запуском. Если вы изменили код, повторите `docker compose up --build -d`. Для выхода из журнала нажмите `Ctrl+C`. Решение и мир используют сеть `irs-gazebo-world_ros` и ROS domain `42`.

### 4. Остановите контейнеры

```bash
docker compose down
cd ../world
docker compose --env-file .env.gui down
```

## Что делает пример

В пакете два узла:

1. `starter_node.py` получает данные камеры, колёс, дальномеров, карты, costmap, статические TF и сигнал готовности. Он предоставляет сервер `/move_to_pose`. Получив цель, он вызывает планировщик через `/compute_path_to_pose` без заданной стартовой позы: её предстоит определить по данным датчиков.
2. `planner_node.py` предоставляет сервер `/compute_path_to_pose` и publisher `/planned_path`. Сейчас при запросе он публикует пустой путь и возвращает отказ.

Оба узла используют `use_sim_time=true`. Отдельный подписчик на `/clock` не требуется. `starter_node.py` пока публикует нулевые `/cmd_vel`, `/odom` и TF с частотой 10 Гц. Это демонстрационные сообщения, а не локализация или управление: ровер не движется и цели завершаются отказом. Участнику нужно реализовать оценку положения, построение пути и движение к цели.

## Интерфейсы задачи

**Входы от симулятора**

| Топик | Тип | Назначение |
|---|---|---|
| `/camera/image_raw/compressed` | `sensor_msgs/msg/CompressedImage` | Изображение; на него подписан пример |
| `/camera/image_raw` | `sensor_msgs/msg/Image` | Альтернативное несжатое изображение |
| `/camera/camera_info` | `sensor_msgs/msg/CameraInfo` | Калибровка камеры |
| `/joint_states` | `sensor_msgs/msg/JointState` | Углы ведущих колёс в `position` |
| `/range/left`, `/range/right` | `sensor_msgs/msg/Range` | Дальномеры |
| `/map`, `/global_costmap/costmap` | `nav_msgs/msg/OccupancyGrid` | Карта и препятствия |
| `/tf_static` | `tf2_msgs/msg/TFMessage` | Позы известных маркеров и неподвижные смещения камеры и дальномеров относительно корпуса; истинной позы движущегося робота здесь нет |
| `/simulation/ready` | `std_msgs/msg/Bool` | Готовность эпизода |
| `/clock` | `rosgraph_msgs/msg/Clock` | При `use_sim_time=true` время доступно через `self.get_clock().now()`; отдельная подписка не нужна |

**Интерфейсы решения**

| Интерфейс | Тип | Что требуется |
|---|---|---|
| `/move_to_pose` | `nav2_msgs/action/NavigateToPose` | Принять цель и сообщить результат движения |
| `/planned_path` | `nav_msgs/msg/Path` | Опубликовать путь в `map` |
| `/cmd_vel` | `geometry_msgs/msg/Twist` | Публиковать `linear.x` и `angular.z` |
| `/odom` | `nav_msgs/msg/Odometry` | Публиковать одометрию `odom` → `base_footprint` |
| `/tf` | `tf2_msgs/msg/TFMessage` | Публиковать собственные `map` → `odom` и `odom` → `base_footprint` |

Подробные требования к поведению и оцениванию приведены в условии задачи.
