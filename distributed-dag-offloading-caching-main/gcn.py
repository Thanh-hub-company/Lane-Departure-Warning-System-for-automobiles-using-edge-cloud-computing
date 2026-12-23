import torch
from torch import nn


class Task:
    def __init__(
        self,
        task_number,
        cpu_cycle=100e6,
        input_data_length=100e3,
        service=1,
        predecessors=None,
        successors=None,
        user_id=None,
        # --- BỔ SUNG THÔNG TIN HỖ TRỢ LÁI XE THÔNG MINH (ITS) ---
        task_type='background',       # 'emergency', 'realtime', hoặc 'background'
        priority=1,                  # Mức ưu tiên (ví dụ: 1-thấp, 2-vừa, 3-cao)
        deadline=1.0,                # Hạn hoàn thành task (giây)
        data_expiry_time=2.0,        # Thời gian hết hạn dữ liệu cảm biến (giây)
        safety_critical=False,       # Cờ đánh dấu task liên quan an toàn tính mạng
        input_sensor_type='none',    # Loại cảm biến đầu vào ('camera', 'lidar', 'radar', 'gps', 'none')
        model_name='none',           # Tên mô hình AI xử lý ('yolov8', 'resnet', 'none', ...)
        required_accuracy=0.0        # Độ chính xác tối thiểu yêu cầu (0.0 đến 1.0)
    ):
        # Thuộc tính DAG & Task cơ bản (Giữ nguyên)
        self.task_number = task_number
        self.cpu_cycle = cpu_cycle
        self.input_data_length = input_data_length
        self.service = service
        self.predecessors = predecessors if predecessors is not None else []
        self.successors = successors if successors is not None else []
        self.user_id = user_id

        # Thuộc tính lái xe thông minh mới
        self.task_type = task_type
        self.priority = priority
        self.deadline = deadline
        self.data_expiry_time = data_expiry_time
        self.safety_critical = safety_critical
        self.input_sensor_type = input_sensor_type
        self.model_name = model_name
        self.required_accuracy = required_accuracy

        # Trạng thái thực thi của task trong mô phỏng
        self.status = 'ready'  # 'ready', 'processing', 'completed', 'failed'
        self.start_time = None
        self.finish_time = None

    def add_predecessor(self, task_id):
        """Thêm task tiền nhiệm vào DAG."""
        if task_id not in self.predecessors:
            self.predecessors.append(task_id)

    def add_successor(self, task_id):
        """Thêm task kế tiếp vào DAG."""
        if task_id not in self.successors:
            self.successors.append(task_id)

    def is_ready(self, completed_task_ids):
        """Kiểm tra xem tất cả các task tiền nhiệm đã hoàn thành chưa."""
        return all(pred in completed_task_ids for pred in self.predecessors)

    def to_dict(self):
        """Chuyển đổi thông tin task thành Dictionary."""
        return {
            'task_number': self.task_number,
            'cpu_cycle': self.cpu_cycle,
            'input_data_length': self.input_data_length,
            'service': self.service,
            'predecessors': self.predecessors,
            'successors': self.successors,
            'user_id': self.user_id,
            'task_type': self.task_type,
            'priority': self.priority,
            'deadline': self.deadline,
            'data_expiry_time': self.data_expiry_time,
            'safety_critical': self.safety_critical,
            'input_sensor_type': self.input_sensor_type,
            'model_name': self.model_name,
            'required_accuracy': self.required_accuracy,
        }

    def __repr__(self):
        return (f"<Task {self.task_number} | Type: {self.task_type} | "
                f"Priority: {self.priority} | Service: {self.service} | "
                f"SafetyCritical: {self.safety_critical}>")


# --- HÀM TRỢ GIÚP TẠO MẠNG VÀ TÍNH NĂNG CHO GCN ---

def generate_task_features(tasks, numberofservices, include_its_features=False):
    """
    Tạo Tensor đặc trưng cho các task node phục vụ GCN.
    
    Args:
        tasks: List hoặc Dict chứa các đối tượng Task.
        numberofservices: Số lượng service phân biệt.
        include_its_features: Bật True nếu muốn bao gồm các đặc trưng lái xe thông minh vào GCN tensor.
    """
    node_features = []
    task_list = tasks.values() if isinstance(tasks, dict) else tasks

    for task in task_list:
        cpu_cycle = task.cpu_cycle / 1e6  # Chuẩn hóa về Triệu chu kỳ (Mcycles)
        input_data_length = task.input_data_length
        num_predecessors = len(task.predecessors)
        num_successors = len(task.successors)

        # One-hot encoding cho Service ID
        service_one_hot = [0] * numberofservices
        if 1 <= task.service <= numberofservices:
            service_one_hot[task.service - 1] = 1

        # Các đặc trưng cơ bản ban đầu
        features = [
            cpu_cycle,
            input_data_length,
            num_predecessors,
            num_successors,
        ] + service_one_hot

        # Nếu bật cờ include_its_features, bổ sung thêm các đặc trưng lái xe vào Vector
        if include_its_features:
            type_map = {'emergency': [1, 0, 0], 'realtime': [0, 1, 0], 'background': [0, 0, 1]}
            task_type_one_hot = type_map.get(str(task.task_type).lower(), [0, 0, 1])

            its_features = [
                float(task.priority),
                float(task.deadline),
                float(task.data_expiry_time),
                1.0 if task.safety_critical else 0.0,
                float(task.required_accuracy)
            ] + task_type_one_hot

            features.extend(its_features)

        node_features.append(features)

    return torch.tensor(node_features, dtype=torch.float)


def generate_edge_index(tasks):
    """
    Tạo edge_index tensor cho GCN dựa trên phụ thuộc DAG của các task.
    """
    if hasattr(tasks, 'nodes') and hasattr(tasks, 'edges'):
        node_ids = list(tasks.nodes())
        node_id_to_idx = {str(node_id): idx for idx, node_id in enumerate(node_ids)}
        edge_index = [
            [node_id_to_idx[str(source)], node_id_to_idx[str(target)]]
            for source, target in tasks.edges()
        ]
        if not edge_index:
            return torch.empty((2, 0), dtype=torch.long)
        return torch.tensor(edge_index, dtype=torch.long).t().contiguous()

    edge_index = []
    task_list = list(tasks.values()) if isinstance(tasks, dict) else list(tasks)
    task_id_to_idx = {str(task.task_number): idx for idx, task in enumerate(task_list)}

    for idx, task in enumerate(task_list):
        for pred_task_number in task.predecessors:
            pred_key = str(pred_task_number)
            if pred_key in task_id_to_idx:
                pred_idx = task_id_to_idx[pred_key]
                # Cạnh đi từ Task tiền nhiệm -> Task hiện tại
                edge_index.append([pred_idx, idx])

    if not edge_index:
        return torch.empty((2, 0), dtype=torch.long)

    return torch.tensor(edge_index, dtype=torch.long).t().contiguous()


class TaskGCN(nn.Module):
    """Small graph feature encoder used by the task-related code paths."""

    def __init__(self, numberofservices, hidden_dim, output_dim, dropout=0.0):
        super().__init__()
        hidden_size = hidden_dim[0] if isinstance(hidden_dim, (list, tuple)) else hidden_dim
        self.encoder = nn.Sequential(
            nn.LazyLinear(hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, output_dim),
        )

    def forward(self, node_features, edge_index=None):
        return self.encoder(node_features)

    def generate_task_features(self, tasks, numberofservices):
        return generate_task_features(tasks, numberofservices)

    def generate_edge_index(self, tasks):
        return generate_edge_index(tasks)


class ServerGCN(nn.Module):
    """Lightweight server feature encoder kept compatible with Broker."""

    def __init__(self, numberofservices, hidden_dim, output_dim, dropout=0.0):
        super().__init__()
        hidden_size = hidden_dim[0] if isinstance(hidden_dim, (list, tuple)) else hidden_dim
        self.encoder = nn.Sequential(
            nn.LazyLinear(hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, output_dim),
        )

    def forward(self, node_features, edge_index=None):
        return self.encoder(node_features)

    def generate_server_features(self, graph, numberofservices):
        features = []
        for _, node_data in graph.nodes(data=True):
            server = node_data.get('server')
            services = getattr(server, 'services', [])
            service_flags = [float(service in services) for service in range(1, numberofservices + 1)]
            features.append(service_flags)
        return torch.tensor(features, dtype=torch.float)

    def generate_edge_index(self, graph):
        edges = list(graph.edges())
        if not edges:
            return torch.empty((2, 0), dtype=torch.long)
        return torch.tensor(edges, dtype=torch.long).t().contiguous()

    def train_gcn(self, node_features, edge_index, optimizer, loss_fn, epochs=100):
        self.train()
        for _ in range(epochs):
            optimizer.zero_grad()
            predictions = self(node_features, edge_index)
            loss = loss_fn(predictions, torch.zeros_like(predictions))
            loss.backward()
            optimizer.step()