from utils import generate_random_dag, generate_random_pos, update_single_user_position
import numpy as np
from task import Task
from agent import Agent
import copy

try:
    from tensorflow.keras.utils import plot_model
except ImportError:  # TensorFlow is optional for the default run path
    plot_model = None

import networkx as nx
import tracemalloc
import matplotlib.pyplot as plt
import time
from gcn import TaskGCN
import torch
from input import GCN_paramaters as gcn_paramaters
import json
from gcn import generate_task_features, generate_edge_index
from collision_service import HybridCollisionS4, risk_sort_key


class DecisionParameters:
    def __init__(self, numberofservices):
        self.distances = {}
        self.servers_per_services = {}
        self.queue_length = {}
        self.cpu_freq = {}
        for n in range(numberofservices + 1):
            self.servers_per_services[n] = []


class User:
    def __init__(
        self, env, id, pos0, application_graph, max_cpu_cycles, max_data_length,
        numberofservices, acc, v0, power, bandwidth, numberofservers, deadline,
        learning_arguments, algorithm, filename_png,
        # --- THAM SỐ BỔ SUNG CHO PHƯƠNG TIỆN GIAO THÔNG (SMART VEHICLE / ITS) ---
        velocity=None,
        direction=0.0,
        battery_level=100.0,
        sensors=None,
        connection_status='connected'
    ):
        self.simulator = None
        self.env = env
        self.id = id
        self.numberofservers = numberofservers
        self.numberofservices = numberofservices
        N0 = 1.3803 * 290 * (10**-23) * bandwidth
        self.snr = power / N0
        self.bw = bandwidth
        self.acc = acc  # Acceleration
        self.v0 = v0    # Velocity 0
        self.to_servers_rate = {}
        self.gamma = 0.9

        # --- BỔ SUNG THUỘC TÍNH PHƯƠNG TIỆN GIAO THÔNG ---
        self.pos0 = pos0
        self.pos = pos0                                                  # Vị trí hiện tại
        self.velocity = v0 if velocity is None else velocity            # Vận tốc của xe
        self.direction = direction                                       # Hướng di chuyển
        self.battery_level = battery_level                               # Mức pin (%)
        self.sensors = sensors if sensors is not None else ['camera', 'lidar', 'radar', 'gps']  # Danh sách cảm biến
        self.current_edge_server = 0                                     # Server Edge hiện tại
        self.next_edge_server = None                                     # Server Edge tiếp theo (dự phòng handover)
        self.connection_status = connection_status                       # Trạng thái kết nối ('connected', 'handover', 'out_of_coverage')
        self.server_distances = {}
        self.sorted_servers_by_distance = []
        self.in_rsu_coverage = True
        self.handover_count = 0

        # Thuộc tính vật lý của phương tiện để Radar xe khác quét và S2/S3 nhận diện
        profiles = [
            ('Ô tô', 1.75, 2.05, 1.45, 1.80),
            ('Xe máy', 0.65, 0.85, 1.05, 1.25),
            ('Xe đạp', 0.45, 0.60, 0.95, 1.15),
            ('Xe ba gác', 1.20, 1.45, 1.40, 1.75),
        ]
        v_type, w_min, w_max, h_min, h_max = profiles[self.id % len(profiles)]
        self.vehicle_type = v_type
        self.width_m = round(float(np.random.uniform(w_min, w_max)), 2)
        self.height_m = round(float(np.random.uniform(h_min, h_max)), 2)
        self.radar_detections = []
        self.blindspot_detected = False
        self.s4_engine = HybridCollisionS4(ttc_threshold_s=3.0, critical_dist_m=10.0)
        self.s4_result = {"warning": "NO", "alert_level": "SAFE", "ttc_s": None, "ai_risk_pct": 0.0, "s4_mode": "Hybrid"}
        self.zone_alerts = {"front": False, "rear": False, "left": False, "right": False}

        # Đóng gói Task DAG và khởi tạo danh sách task
        self.max_cpu_cycles = max_cpu_cycles
        self.max_data_length = max_data_length
        self.numberoftasks = self.task_generate(
            application_graph, max_cpu_cycles, max_data_length, numberofservices,
            acc, v0, power, bandwidth, numberofservers
        )
        self.deadline = deadline
        self.nearest_server = 0

        self.reset()
        self.complete = False
        self.time_step = 0

        self.node_features = generate_task_features(self.tasks_init, self.numberofservices)
        self.edge_index = generate_edge_index(self.DAG)

    @property
    def current_position(self):
        """Property truy cập vị trí hiện tại của phương tiện."""
        return self.pos

    @current_position.setter
    def current_position(self, value):
        self.pos = value

    def setpos0(self):
        self.pos = self.pos0

    def find_nearest_server(self, servers):
        distances = {}
        for s in servers.values():
            # Tính khoảng cách giữa xe và các server Edge/RSU
            distances[s.id] = np.sqrt(np.power(self.pos[0] - s.pos[0], 2) + np.power(self.pos[1] - s.pos[1], 2))

        nearest_server = min(distances, key=distances.get)
        self.server_distances = distances
        self.rate_to_gateway = self.bw * np.log2(1 + self.snr / np.power(max(distances[nearest_server], 1e-3), 2))
        for s in servers.values():
            self.to_servers_rate[s.id] = self.bw * np.log2(1 + self.snr / np.power(max(distances[s.id], 1e-3), 2))

        # Cập nhật thông tin Edge Server hiện tại & dự phòng Handover
        prev_server = getattr(self, 'current_edge_server', nearest_server)
        self.current_edge_server = nearest_server
        self.nearest_server = nearest_server

        # Sắp xếp danh sách server theo khoảng cách tăng dần (phục vụ handover & spillover)
        sorted_servers = sorted(distances, key=distances.get)
        self.sorted_servers_by_distance = sorted_servers
        if len(sorted_servers) > 1:
            self.next_edge_server = sorted_servers[1]
        else:
            self.next_edge_server = nearest_server

        # Kiểm tra vùng phủ sóng RSU/MEC
        coverage_radius = getattr(self.simulator, 'rsu_coverage_radius', float('inf')) if self.simulator else float('inf')
        self.in_rsu_coverage = distances[nearest_server] <= coverage_radius

        # Kiểm tra trạng thái chuyển vùng kết nối (Handover)
        handover_enabled = getattr(self.simulator, 'handover_enabled', True) if self.simulator else True
        if handover_enabled and prev_server != nearest_server:
            self.connection_status = 'handover'
            self.handover_count += 1
        elif not self.in_rsu_coverage:
            self.connection_status = 'out_of_coverage'
        else:
            self.connection_status = 'connected'

        return nearest_server

    def update_mobility(self, ts=0.010):
        """Cập nhật chuyển động, vị trí, vận tốc, hướng di chuyển và trạng thái kết nối của xe."""
        if self.simulator is not None:
            if not getattr(self.simulator, 'mobility_enabled', True):
                return
            dirs = getattr(self.simulator, 'user_directions', None)
            if isinstance(dirs, (list, tuple)) and 0 <= self.id < len(dirs):
                self.direction = dirs[self.id]
            elif isinstance(dirs, dict) and self.id in dirs:
                self.direction = dirs[self.id]

            self.pos = update_single_user_position(
                self.simulator.xlim, self.simulator.ylim, self.pos,
                self.direction,
                self.simulator.street_positions_x, self.simulator.street_positions_y,
                self.simulator.vmax, self.simulator.vmin,
                self.simulator.street_width, ts
            )

            if hasattr(self.simulator, 'servers') and self.simulator.servers:
                self.nearest_server = self.find_nearest_server(self.simulator.servers)
        else:
            # Mô hình chuyển động vật lý dự phòng
            if isinstance(self.v0, (int, float)):
                v_x = self.v0 * np.cos(np.radians(self.direction)) if isinstance(self.direction, (int, float)) else self.v0
                v_y = self.v0 * np.sin(np.radians(self.direction)) if isinstance(self.direction, (int, float)) else 0
            else:
                v_x, v_y = self.v0[0], self.v0[1]

            acc_x = self.acc[0] if isinstance(self.acc, (list, tuple, np.ndarray)) else self.acc
            acc_y = self.acc[1] if isinstance(self.acc, (list, tuple, np.ndarray)) else 0

            self.pos = (
                self.pos[0] + 0.5 * acc_x * np.power(ts, 2) + v_x * ts,
                self.pos[1] + 0.5 * acc_y * np.power(ts, 2) + v_y * ts
            )

        # Mô phỏng tiêu thụ pin nhẹ theo thời gian
        if self.battery_level > 0:
            self.battery_level = max(0.0, self.battery_level - 0.001 * ts)

    def get_vehicle_state(self):
        """Trả về dictionary chứa toàn bộ thông tin trạng thái của xe."""
        return {
            'user_id': self.id,
            'position': self.pos,
            'current_position': self.pos,
            'velocity': self.velocity,
            'direction': self.direction,
            'battery_level': self.battery_level,
            'sensors': self.sensors,
            'current_edge_server': self.current_edge_server,
            'next_edge_server': self.next_edge_server,
            'connection_status': self.connection_status,
            'nearest_server': self.nearest_server
        }

    def adjust_deadline(self, newvalue):
        self.deadline = self.deadline + 0.1 * (newvalue - self.deadline)

    def task_generate(self, DAG, max_cpu_cycles, max_data_length, numberofservices, acc, v0, power, bandwidth, numberofservers):
        self.DAG = nx.DiGraph(DAG)
        self.tasks_init = {}
        for edge in DAG.edges:
            self.DAG[edge[0]][edge[1]]['datalength'] = int(self.DAG[edge[0]][edge[1]]['datalength'] * max_data_length)
        self.DAG2 = self.DAG.copy()
        topological_order = nx.topological_sort(self.DAG)
        for i in list(topological_order):
            node = self.DAG.nodes[i]
            if node['service'] > 0:
                if isinstance(node['service'], int) and 1 <= node['service'] <= numberofservices:
                    service_id = node['service']
                else:
                    raw_service = float(node['service'])
                    if raw_service <= 1.0:
                        service_id = int(numberofservices * raw_service)
                    else:
                        service_id = int(numberofservices * (raw_service - 1)) + 1
                service_id = max(1, min(numberofservices, service_id))
                self.tasks_init[i] = Task(
                    user_id=self.id, tasknumber=i,
                    cpu_cycles=int(max_cpu_cycles * node['cpucycle']),
                    service=service_id,
                    DAG=self.DAG
                )
                self.DAG2.nodes[i]['cpucycle'] = int(max_cpu_cycles * node['cpucycle'])
                self.DAG2.nodes[i]['service'] = service_id
                self.DAG2.nodes[i]['input'] = self.tasks_init[i].input_data_length
        self.DAG.remove_node('0')

        self.tasks = copy.deepcopy(self.tasks_init)
        self.lasttask = i

        if False:
            plt.figure(figsize=(12, 8))
            pos = nx.nx_agraph.graphviz_layout(self.DAG2, prog="dot")
            nx.draw(self.DAG2, pos, with_labels=False, node_color='skyblue', node_size=2000, edge_color='gray', linewidths=1, font_size=15, font_color='black', font_weight='bold', arrows=True)
            node_labels = {node: f"{node}\n{self.DAG2.nodes[node]}" for node in self.DAG2.nodes}
            nx.draw_networkx_labels(self.DAG2, pos, labels=node_labels, font_size=10)
            edge_labels = {(u, v): f"{self.DAG2[u][v]['datalength']}" for u, v in self.DAG2.edges}
            nx.draw_networkx_edge_labels(self.DAG2, pos, edge_labels=edge_labels, font_size=10)
            plt.title("DAG with Node and Edge Attributes")
            plt.savefig(f"dags/DAG_with_Node_and_Edge_Attributes_user_{self.id}.png")
            plt.close()
        return len(self.DAG.nodes.items())

    def reset(self):
        self.tasks = copy.deepcopy(self.tasks_init)
        self.ongoing_tasks = {}
        self.done_tasks = {}
        self.finish_time_of_application = float('inf')
        self.handover_count = 0
        self.deadline_met = False
        self.early_exited = False

    def heading_angle_rad(self):
        """Chuyển hướng di chuyển thành góc radian trên mặt phẳng 2D."""
        if self.direction == "+horizontal":
            return 0.0
        if self.direction == "-horizontal":
            return np.pi
        if self.direction == "+vertical":
            return np.pi / 2.0
        if self.direction == "-vertical":
            return -np.pi / 2.0
        if isinstance(self.direction, (int, float)):
            return float(np.radians(self.direction))
        return 0.0

    def scan_blind_spot(self):
        """Radar quét liên tục vùng điểm mù quanh xe để phát hiện các phương tiện lân cận."""
        if self.simulator is None or not getattr(self.simulator, 'users', None):
            self.radar_detections = []
            self.blindspot_detected = False
            return []

        cfg = getattr(self.simulator, 'input_dict', {})
        radar_range = float(cfg.get('radar_range_m', 60.0))
        front_range = float(cfg.get('radar_front_range_m', 90.0))
        min_ang = float(cfg.get('radar_blindspot_min_angle_deg', 60.0))
        max_ang = float(cfg.get('radar_blindspot_max_angle_deg', 170.0))
        scan_360 = bool(cfg.get('radar_360_fallback', False))
        heading = self.heading_angle_rad()

        detections = []
        zones = {"front": False, "rear": False, "left": False, "right": False}
        for other in self.simulator.users.values():
            if other.id == self.id:
                continue
            dx = other.pos[0] - self.pos[0]
            dy = other.pos[1] - self.pos[1]
            dist = float(np.hypot(dx, dy))
            if dist <= front_range:
                theta = float(np.arctan2(dy, dx))
                diff = float(np.arctan2(np.sin(theta - heading), np.cos(theta - heading)))
                rel_deg = abs(float(np.degrees(diff)))
                if rel_deg <= 55.0:
                    zone = "front"
                    side = "Trước"
                elif rel_deg >= 145.0:
                    zone = "rear"
                    side = "Sau"
                elif diff > 0:
                    zone = "left"
                    side = "Trái"
                else:
                    zone = "right"
                    side = "Phải"

                if zone != "front" and dist > radar_range:
                    continue

                if scan_360 or (min_ang <= rel_deg <= max_ang) or zone in ("front", "rear"):
                    # Tính vận tốc tiến lại gần (closing speed) theo vector vận tốc tương đối
                    ego_vx = float(self.velocity) * float(np.cos(heading))
                    ego_vy = float(self.velocity) * float(np.sin(heading))
                    oth_h = other.heading_angle_rad()
                    oth_vx = float(other.velocity) * float(np.cos(oth_h))
                    oth_vy = float(other.velocity) * float(np.sin(oth_h))
                    ux, uy = dx / max(dist, 1e-3), dy / max(dist, 1e-3)
                    closing_speed = float((ego_vx - oth_vx) * ux + (ego_vy - oth_vy) * uy)
                    lateral_m = abs(float(dist * np.sin(diff)))
                    # Phía trước: chỉ xét trong làn mình (±2.0m); 2 bên điểm mù & phía sau: quét tới làn kề (±4.5m)
                    if zone == "front" and lateral_m > 2.0:
                        continue
                    if zone != "front" and lateral_m > 4.5:
                        continue
                    s4 = self.s4_engine.evaluate(
                        distance_m=dist,
                        ego_speed_mps=float(self.velocity),
                        closing_speed_mps=closing_speed,
                        rel_angle_deg=rel_deg,
                        vehicle_type=other.vehicle_type,
                        width_m=other.width_m,
                        height_m=other.height_m,
                    )
                    if s4["warning"] == "YES":
                        zones[zone] = True
                    detections.append({
                        "target_id": int(other.id),
                        "vehicle_type": other.vehicle_type,
                        "width_m": other.width_m,
                        "height_m": other.height_m,
                        "distance_m": round(dist, 2),
                        "closing_mps": round(closing_speed, 2),
                        "rel_angle_deg": round(rel_deg, 1),
                        "side": side,
                        "zone": zone,
                        "pos": [float(other.pos[0]), float(other.pos[1])],
                        "ttc_s": s4["ttc_s"],
                        "ai_risk_pct": s4["ai_risk_pct"],
                        "s4_warning": s4["warning"],
                        "alert_level": s4.get("alert_level", "WARNING" if s4["warning"] == "YES" else "SAFE"),
                        "s4_mode": s4["s4_mode"],
                    })

        detections.sort(key=risk_sort_key)
        self.radar_detections = detections
        self.zone_alerts = zones
        self.blindspot_detected = len(detections) > 0
        if detections:
            d0 = detections[0]
            self.s4_result = {
                "warning": d0["s4_warning"],
                "alert_level": d0["alert_level"],
                "ttc_s": d0["ttc_s"],
                "ai_risk_pct": d0["ai_risk_pct"],
                "s4_mode": d0["s4_mode"],
            }
        else:
            self.s4_result = {
                "warning": "NO",
                "alert_level": "SAFE",
                "ttc_s": None,
                "ai_risk_pct": 0.0,
                "s4_mode": self.s4_result.get("s4_mode", "Hybrid"),
            }
        return detections

    def step(self, ts):
        # Cập nhật vị trí và trạng thái chuyển động của phương tiện
        self.update_mobility(ts)
        # Quét radar vùng điểm mù quanh xe
        self.scan_blind_spot()

        task = self.decision_on_task()
        self.task_embeddings = None
        dirs = getattr(self.simulator, 'user_directions', None) if self.simulator else None
        if isinstance(dirs, (list, tuple)) and 0 <= self.id < len(dirs):
            user_dir = dirs[self.id]
        elif isinstance(dirs, dict) and self.id in dirs:
            user_dir = dirs[self.id]
        else:
            user_dir = self.direction

        server_loads = [s.estimated_wait_time() for s in self.simulator.servers.values()] if self.simulator else None
        observation = self.simulator.servers[self.nearest_server].agent.state(
            task, self.tasks_init, self.done_tasks, self.deadline,
            self.simulator.server_service_info, nearest_server_id=self.nearest_server,
            user_direction=user_dir, DAG=self.DAG, Embeddings=self.task_embeddings,
            server_loads=server_loads
        )

        return task, observation

    def decision_on_task(self):
        for task0 in self.ongoing_tasks.values():
            if task0.assigned_server == -1:
                return task0
        task = None
        if len(self.tasks.values()):
            t = min(self.tasks.values(), key=lambda obj: obj.result.ready_time)
            task = t
            self.tasks.pop(t.task_number)
            self.ongoing_tasks[t.task_number] = t
        return task

    def decision_on_task1(self):
        for task0 in self.ongoing_tasks.values():
            if task0.assigned_server == -1:
                return task0
        task = None
        for t in self.tasks.values():
            if len(t.not_done_predecessors) == 0:
                task = t
                self.tasks.pop(t.task_number)
                self.ongoing_tasks[t.task_number] = t
                break
        return task

    def decision_on_server(self, observation, task):
        if task is None:
            return -1
        else:
            if self.simulator.alg == "random":
                return np.random.choice(self.numberofservers)
            if self.simulator.alg == "nearest_server":
                return self.nearest_server
            if self.simulator.alg == "nearest_server_with_spillover":
                # Gửi lên server gần nhất; nếu bận vượt ngưỡng thì chuyển sang server tiếp theo
                candidates = self.sorted_servers_by_distance if self.sorted_servers_by_distance else [self.nearest_server]
                load_th = getattr(self.simulator, 'busy_load_threshold', 60.0)
                queue_th = getattr(self.simulator, 'busy_queue_threshold', 3)
                for sid in candidates:
                    if not self.simulator.servers[sid].is_busy(load_th, queue_th):
                        return sid
                # Nếu tất cả server đều bận, chọn server có thời gian chờ ước lượng nhỏ nhất
                return min(candidates, key=lambda sid: self.simulator.servers[sid].estimated_wait_time())
            if self.simulator.alg == "nearest_with_service":
                servers_per_services = {}
                for s in self.simulator.servers.values():
                    for service in s.services:
                        if service not in servers_per_services:
                            servers_per_services[service] = []
                        servers_per_services[service].append(s.id)
                if task.service not in servers_per_services:
                    print(f"Service {task.service} not available in any server.")
                    return np.random.choice(self.numberofservers)
                return np.random.choice(servers_per_services[task.service])
            else:
                if np.random.rand() < self.simulator.beta:
                    servers_per_services = {}
                    for s in self.simulator.servers.values():
                        for service in s.services:
                            if service not in servers_per_services:
                                servers_per_services[service] = []
                            servers_per_services[service].append(s.id)
                    if task.service not in servers_per_services:
                        return np.random.choice(self.numberofservers)
                    return np.random.choice(servers_per_services[task.service])
                else:
                    return self.simulator.servers[self.nearest_server].offloading_desicion(observation, task, user=self)

    def weights_adjustement(self, broker_state_dict, coeff):
        local_state_dict = self.simulator.servers[self.nearest_server].agent.agent.TrainNet.model.state_dict()
        averaged_state_dict = {}
        for name, local_param in local_state_dict.items():
            broker_param = broker_state_dict[name]
            broker_param = broker_param.to(local_param.device)
            averaged_param = (1 - coeff) * local_param + coeff * broker_param
            averaged_state_dict[name] = averaged_param
        self.simulator.servers[self.nearest_server].agent.agent.TrainNet.model.load_state_dict(averaged_state_dict)
        self.simulator.servers[self.nearest_server].agent.agent.update_target_model()

    def weights_adjustement0(self, broker_weitghs, coeff):
        average_weights = [(wa * (1 - coeff) + wb * coeff) for wa, wb in zip(self.simulator.servers[self.nearest_server].agent.agent.TrainNet.model.get_weights(), broker_weitghs)]
        self.simulator.servers[self.nearest_server].agent.agent.TrainNet.model.set_weights(average_weights)
        self.simulator.servers[self.nearest_server].agent.agent.update_target_model()

    def attach(self, simulator):
        self.simulator = simulator

    def run(self):
        timestep = 0.010
        task, observation = self.step(timestep)
        self.time_step += 1
        done_list = False
        self.complete = False
        trajectory = []
        self.sum_computinglatency = 0
        self.sum_datatransferlatency = 0
        self.sum_predlatency = 0
        self.sum_servicelatency = 0
        self.sum_waiting_latency = 0

        while not self.complete:
            action = self.decision_on_server(observation, task)
            self.simulator.servers[action].numberofconnectedusers += 1

            if task.predecessors:
                task.result.pred_latency = max([self.done_tasks[t].result.finish_time + self.simulator.between_server_costs[self.done_tasks[t].assigned_server, action] * self.done_tasks[t].outputs_length[task.task_number] for t in task.predecessors])
            else:
                task.result.pred_latency = 0

            if task.input_data_length > 0:
                task.result.data_transfer_latency = task.input_data_length * ((1.0 / self.rate_to_gateway) + self.simulator.between_server_costs[self.nearest_server, action])
            else:
                task.result.data_transfer_latency = 0

            if self.connection_status == 'handover' and getattr(self.simulator, 'handover_enabled', True):
                task.result.data_transfer_latency += getattr(self.simulator, 'handover_delay', 0.02)

            self.simulator.servers[action].execute_task(task)

            while not task.done:
                yield self.env.timeout(1)

            self.sum_computinglatency += task.result.computing_latency
            self.sum_datatransferlatency += task.result.data_transfer_latency
            self.sum_predlatency += task.result.pred_latency
            self.sum_servicelatency += task.result.service_latency
            self.sum_waiting_latency += task.result.waiting_latency

            self.done_tasks[task.task_number] = task
            early_exit_enabled = self.simulator.input_dict.get('early_exit_enabled', False)
            radar_physics = self.simulator.input_dict.get('radar_physics_enabled', True)
            no_object_prob = self.simulator.input_dict.get('no_object_prob', 0.3)
            max_lat = self.simulator.input_dict.get('max_blindspot_latency', self.deadline)
            safety_enabled = self.simulator.input_dict.get('safety_constraints_enabled', True)

            no_moving_object = (not self.blindspot_detected) if radar_physics else (np.random.rand() < no_object_prob)

            if early_exit_enabled and task.service == 1 and len(task.successors) > 0 and no_moving_object:
                # Radar S1 không phát hiện vật di chuyển -> Early-Exit, không cần offload S2, S3, S4
                self.complete = True
                self.early_exited = True
                self.finish_time_of_application = task.result.finish_time
                self.deadline_met = self.finish_time_of_application < max_lat
                reward = 1.5
                done = True
                self.tasks.clear()
            elif len(task.successors):
                for ts in task.successors:
                    self.tasks[ts].not_done_predecessors.remove(task.task_number)
                    if len(self.tasks[ts].not_done_predecessors) == 0:
                        self.tasks[ts].result.ready_time = task.result.finish_time
                reward = 0
                done = False
            else:
                self.complete = True
                self.finish_time_of_application = task.result.finish_time
                self.deadline_met = self.finish_time_of_application < max_lat

                if safety_enabled:
                    if self.finish_time_of_application < max_lat:
                        reward = 1.0 + max(0.0, (max_lat - self.finish_time_of_application) / max_lat)
                    else:
                        reward = -5.0 - min(5.0, (self.finish_time_of_application - max_lat) / max_lat)
                else:
                    reward = 1 if self.finish_time_of_application < self.deadline else -1

                if self.simulator.updatedeadline:
                    self.adjust_deadline(self.finish_time_of_application)

                done = True

            task0 = task
            task, next_observation = self.step(timestep)
            if action >= 0:
                trajectory.append({'s': observation, 'a': action, 'r': reward, 's2': next_observation, 'done': done, 'node_features': self.node_features.clone(), 'edge_index': self.edge_index.clone(), 'embedding_index': int(task0.task_number) - 1})
            observation = next_observation

        while len(trajectory):
            exp = trajectory.pop(-1)
            if exp['done']:
                G = exp['r']
            else:
                G = exp['r'] + self.gamma * G
                exp['r'] = G
                exp['done'] = True
            self.simulator.servers[self.nearest_server].agent.agent.TrainNet.add_experience(exp)