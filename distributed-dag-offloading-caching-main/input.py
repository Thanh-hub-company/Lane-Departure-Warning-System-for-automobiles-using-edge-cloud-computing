INPUT_DICT = {
    # --- THAM SỐ CŨ (GIỮ NGUYÊN) ---
    'Folder': 'blindspot_ddqn',
    'alg': 'blindspot_ddqn', # {blindspot_ddqn, blindspot_queue_aware_DQN, nearest_server_with_spillover, nearest_server, nearest_with_service, direction_nearestserver_prev_servers_plus_service_per_serverDQN, ...}
    'comment': '',
    'SimulationTime': 1,
    'Number of users': 20,
    'Number of servers': 10,
    'Number of tasks for each user': 5,
    'Number of services': 5,
    'server capacity': 2, # Ks = 2 dịch vụ/server (ví dụ: [Y1, R2])
    'service_idle_ttl': 3, # Số bước không dùng trước khi xóa dịch vụ rỗi để tải dịch vụ mới từ Cloud
    'service_short_names': {
        1: 'Y1',  # YOLO1 - Nhận diện
        2: 'Y2',  # YOLO2 - Khoảng cách
        3: 'R1',  # Radar1 - Trước
        4: 'R2',  # Radar2 - Điểm mù hông/cửa
        5: 'R3',  # Radar3 - Đuôi xe
    },
    'service_data_lengths_mbits': {
        1: 40.0,  # Y1 (YOLO1 ~5 MB = 40 Mbits)
        2: 25.0,  # Y2 (YOLO2 ~3.1 MB = 25 Mbits)
        3: 0.8,   # R1 (Radar trước ~100 KB = 0.8 Mbits)
        4: 1.0,   # R2 (Radar điểm mù hông/cửa ~125 KB = 1.0 Mbits)
        5: 0.8,   # R3 (Radar đuôi xe ~100 KB = 0.8 Mbits)
    },
    'seed': 30,
    'xlim': 1000,
    'ylim': 1000,
    'max_cpu_cycles': 1000,  # Mcycle (YOLO Y1/Y2 ~500-1000 Mcycle -> <1s trên RSU; Radar R1-R3 ~30-60 Mcycle)
    'max_data_length': 4e6,  # bits (Camera ~50KB-500KB; Radar ~10-100KB)
    'min_cpu_frquency': 1.0,  # Gcycle/sec
    'max_cpu_frquency': 20, # Gcycle/sec
    'min_service_data_length': 5,   # Mbits (Radar R1/R2/R3 nhẹ)
    'max_service_data_length': 50,  # Mbits (YOLO Y1/Y2)

    'min_rate_between_servers': 40,  # Mbit/sec
    'max_rate_between_servers': 100, # Mbit/sec (WiFi/V2X ~100 Mbps)

    'min_load_on_server': 0.2, # Mcycle
    'max_load_on_server': 60,  # Mcycle

    'Min rate to cloud': 20, # Mbit/sec
    'Max rate to cloud': 50, # Mbit/sec
    'Power': 10000, # wat
    'Bandwidth': 100000000, # 100 Mbps sát thực tế WiFi/V2X
    'Number of episodes': 150000,
    'Number of runs': 1,
    'filling steps': 500,
    'steps to updates': 100,
    'deadline': 3.0,  # Tổng thời gian thực hiện cảnh báo điểm mù < 3s
    'update deadline': True,
    'beta': 0.1, # transfer learning parameter

    'velocity': 50, # km/h (vận tốc xe mặc định cho bài toán ITS/điểm mù)
    'handover_delay': 0.02, # giây (độ trễ chuyển vùng RSU)
    'busy_load_threshold': 60.0, # Mcycle (ngưỡng tải xác định server đang bận)
    'busy_queue_threshold': 3, # số tác vụ tối đa trước khi coi server là bận
    'federated_learning_param_server': 0.0,
    'caching decision enabled': True,

    # --- CẤU HÌNH BÀI TOÁN CẢNH BÁO ĐIỂM MÙ (BLIND-SPOT WARNING) ---
    'dag_file': 'dag_blindspot.json',
    'blindspot_services': {
        1: 'Y1_yolo_detect',        # Camera YOLO1: nhận diện phương tiện
        2: 'Y2_yolo_distance',      # Camera YOLO2: đo khoảng cách/kích thước
        3: 'R1_radar_front',        # Radar1: quét phía trước
        4: 'R2_radar_side_door',    # Radar2: quét điểm mù 2 bên & cánh cửa
        5: 'R3_radar_rear',         # Radar3: quét đuôi xe
    },
    'blindspot_objects': ['car', 'motorbike', 'bicycle', 'three_wheeler'],
    'max_blindspot_latency': 3.0,           # Ngưỡng thời gian thực cứng: sum(time) < 3s
    'early_exit_enabled': True,             # Dừng sớm nếu S1 (Radar) không phát hiện vật di chuyển
    'no_object_prob': 0.3,                  # Xác suất dự phòng khi tắt radar_physics_enabled
    'radar_physics_enabled': True,          # Quét radar vật lý liên tục quanh xe trên bản đồ 2D
    'radar_range_m': 60.0,                  # Bán kính quét điểm mù quanh xe (mét)
    'radar_blindspot_min_angle_deg': 60.0,  # Góc lệch tối thiểu so với hướng xe chạy (độ) - phủ kín vùng hông xe
    'radar_blindspot_max_angle_deg': 170.0, # Góc lệch tối đa (vùng điểm mù 2 bên hông - phía sau)
    'radar_360_fallback': False,            # False: chỉ quét 2 vùng điểm mù; True: quét 360 độ

    # --- BỔ SUNG CHO BÀI TOÁN HỖ TRỢ LÁI XE THÔNG MINH (ITS / EDGE COMPUTING) ---
    'task_types': ['emergency', 'realtime', 'background'],  # Loại task
    'task_deadlines': {                                    # Deadline theo từng loại task (giây)
        'emergency': 0.05,
        'realtime': 0.2,
        'background': 1.0
    },
    'task_priorities': {                                   # Mức độ ưu tiên task (Mức ưu tiên: Khẩn cấp > Thời gian thực > Nền)
        'emergency': 3,
        'realtime': 2,
        'background': 1
    },
    'max_velocity': 120,                                   # Tốc độ xe tối đa (km/h)
    'rsu_coverage_radius': 300,                            # Bán kính phủ sóng RSU/MEC (mét)
    'min_battery_level': 15.0,                             # Mức pin tối thiểu của xe (%)
    'data_transmission_cost': 0.05,                        # Chi phí truyền dữ liệu (đơn vị chi phí / Mbit)

    # Cờ điều khiển các ràng buộc và tính năng
    'mobility_enabled': True,                              # Bật/tắt mô hình di chuyển (mobility)
    'handover_enabled': True,                              # Bật/tắt chuyển vùng kết nối (handover)
    'safety_constraints_enabled': True                     # Bật/tắt các ràng buộc an toàn (safety constraints)
}

learning_arg = {
    'batch_size': 128,
    'learning_rate': 0.001,
    'hidden_units': [128],
    'gamma': 0.9,
    'max_experiences': 10000,
    'min_experiences': 128,
    'epsilon': 0.001,
    #'epsilon': 0.0,
    'maximum_exploration': 5000,  # Maximum exploration step
}

GCN_paramaters = {
    'layers': [64, 64],
    'dropout': 0.5,
    'output_dim': 1,
    'learning_rate': 0.001,
}