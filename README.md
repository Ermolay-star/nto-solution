# Решение участника

Это стартовый пример на ROS 2 Jazzy. Контейнер собирает пакет из `src/` и запускает `solution.launch.py`. В примере один Python-узел: он показывает, как подписаться на интерфейсы симулятора, поднять action-серверы и публиковать выходные данные.

## Запуск

Нужны Docker Compose и репозитории `world` и `solution`, подключённые к сети `irs-gazebo-world_ros`. Карта `training_01` и статические TF маркеров приходят из симулятора через ROS; отдельно монтировать их в контейнер решения не нужно.

Один раз создайте локальный `.env`:

```bash
cp .env.example .env
```

Сначала запустите симулятор из его репозитория:

```bash
cd ../world
docker compose --env-file .env.gui up -d
docker compose --env-file .env.gui logs -f
```

После сообщения `Episode ready` запустите решение из этого репозитория:

```bash
cd ../solution
docker compose up --build -d
docker compose logs -f solution
```

Решение автоматически собирается и стартует. При изменении Python-кода перезапустите его, чтобы пересобрать пакет:

```bash
docker compose restart solution
```

Узлы решения и симуляции работают в ROS domain `42`. Посмотреть узлы и топики из контейнера решения:

```bash
docker compose exec solution bash -lc 'source /workspace/install/setup.bash && ros2 node list'
docker compose exec solution bash -lc 'source /workspace/install/setup.bash && ros2 topic list'
```

Остановите решение и симулятор:

```bash
docker compose down
cd ../world
docker compose --env-file .env.gui down
```

## Что делает пример

Код находится в `src/irs_solution/irs_solution/starter_node.py`. Узел читает камеру, калибровку, энкодеры, дальномеры, время, карту, costmap, статические TF маркеров и `/simulation/ready`. Сейчас он только запоминает последние сообщения; обработку данных участник добавляет сам.

Узел запускает action-серверы `/move_to_pose` (`nav2_msgs/action/NavigateToPose`) и `/compute_path_to_pose` (`nav2_msgs/action/ComputePathToPose`). Они принимают запрос и завершают его отказом, потому что в примере ещё нет локализации, планировщика и контроллера. Это ожидаемо: ровер не поедет, а баллы за такой каркас будут нулевыми. Для изучения структуры action-сервера есть [минимальный пример ROS 2 на Python](https://github.com/ros2/examples/tree/jazzy/rclpy/actions/minimal_action_server).

Пока решение публикует безопасную команду остановки и демонстрационные нулевые `/odom`, `/solution/pose`, TF и пустой `/planned_path`. Эти значения не являются оценкой реального положения робота. Их нужно заменить вычисленной одометрией, оценкой в `map`, путём и управлением.

## Интерфейсы задачи

| Направление | Интерфейс | Тип |
|---|---|---|
| Вход | `/camera/image_raw/compressed` | `sensor_msgs/msg/CompressedImage` |
| Вход | `/camera/camera_info` | `sensor_msgs/msg/CameraInfo` |
| Вход | `/joint_states` | `sensor_msgs/msg/JointState` |
| Вход | `/range/left`, `/range/right` | `sensor_msgs/msg/Range` |
| Вход | `/clock` | `rosgraph_msgs/msg/Clock` |
| Вход | `/simulation/ready` | `std_msgs/msg/Bool` |
| Вход | `/map`, `/global_costmap/costmap` | `nav_msgs/msg/OccupancyGrid` |
| Вход | `/tf_static` | `tf2_msgs/msg/TFMessage` |
| Выход | `/cmd_vel` | `geometry_msgs/msg/Twist` |
| Выход | `/odom` | `nav_msgs/msg/Odometry` |
| Выход | `/solution/pose` | `geometry_msgs/msg/PoseStamped`, frame `map` |
| Выход | `/planned_path` | `nav_msgs/msg/Path`, frame `map` |
| Выход | `/tf` | Собственные `map → odom → base_footprint` |
| Action-сервер | `/move_to_pose` | `nav2_msgs/action/NavigateToPose` |
| Action-сервер | `/compute_path_to_pose` | `nav2_msgs/action/ComputePathToPose` |

Симулятор не выдаёт готовый `/odom` и динамический TF истинной позы. Не читайте истинную позу или начальную pose из файлов мира. Используйте разрешённые сенсоры, `/map`, costmap и статические TF известных маркеров. Подробности интерфейсов и критерии проверки приведены в официальном условии задачи.
