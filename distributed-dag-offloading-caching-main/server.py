import random

from utils import generate_random_pos
import numpy as np
from task import Task
from agent import Agent
import time
from gcn import TaskGCN
import torch
from input import GCN_paramaters as gcn_paramaters
from input import INPUT_DICT as input_dict
class Server:
    """Server Class

    This class defines a server.

    Attributes
    ----------
        id : int
            the ID of the server
        pos : tuple(float,float)
            server's position
        services : list[int]
            The list of the services on server
        task_queue : list[Task]
            The list of the task assigned to the server
        frequency : float
            CPU cycle frequency of the server
        ongoing_task: Task
            indicate the ongoing task
    .. note::
        for now, server's position, server's frequency and the services on the server is assigned randomly.
    """

    def __init__(self,env,id,numberofservices, xlim, ylim,min_freq,max_freq,iscloud,minload,maxload,minratetocloud,maxratetocloud):
        """Initiates a Server object.

        Arg
        ----------
            id : int
                The id of the server
            numberofservices : int
                The number of services
            xlim :
                Maximum of x
            ylim
                Maximum of y
            min_freq
                minimum of cpu frequency
            max_freq
                maximum of cpu frequency

        Returns
        -------
        None

        """
        self.simulator=None
        self.env=env
        self.id = id
        self.capacity = input_dict['server capacity']  #TODO set PARAMETERS
        # define server position

        #assign random service for the server
        self.numberofservices = numberofservices
        self.task_queue=[]
        self.load = np.random.randint(low=5*minload, high=5*maxload)/5.0 #TODO set PARAMETERS
        self.base_load = self.load
        self.dynamic_load = 0.0
        self.ongoing_task=None
        if iscloud:
            self.services = list(range(0, numberofservices+1))
            self.frequency = max_freq * (10 ** 9)
            self.pos = (250*xlim,250*ylim)
            self.rate_to_cloud = 10000 * (10 ** 9)
        else:
            self.services = [0] + random.sample(range(1, numberofservices + 1), self.capacity)
            #self.services=[0]  #TODO set PARAMETERS
            self.frequency = np.random.randint(low=5*min_freq, high=5*max_freq)/5.0 * (10 ** 9)
            self.pos = generate_random_pos(xlim, ylim)
            
            self.rate_to_cloud = np.random.randint(low=minratetocloud, high=maxratetocloud) * (10 ** 6)  # Mbit/sec -> bit/sec
        self.statistic={}
        self.statistic['service required counter']={}
        self.statistic['service required counter'][0]=0
        self.statistic['service required counter'][1]=0
        self.time_step = 0
        self.numberofconnectedusers = 0
        self.servers_with_service=[]
        self.service_last_used = {s: 0 for s in self.services if s > 0}
        self.cloud_events = []

    def reset_dynamic_load(self):
        """Đặt lại tải hàng đợi động đầu mỗi episode."""
        self.dynamic_load = 0.0
        self.load = self.base_load
        self.task_queue = []
        self.numberofconnectedusers = 0
        self.cloud_events = []

    def estimated_wait_time(self):
        """Ước lượng thời gian chờ (giây) dựa trên tải động hiện tại và số kết nối."""
        effective_load = self.load + self.numberofconnectedusers * 10.0
        return (effective_load * (10**6)) / self.frequency

    def is_busy(self, load_threshold=None, queue_threshold=None):
        """Kiểm tra server có đang bận vượt ngưỡng hay không."""
        if load_threshold is None:
            load_threshold = input_dict.get('busy_load_threshold', 60.0)
        if queue_threshold is None:
            queue_threshold = input_dict.get('busy_queue_threshold', 3)
        return (
            self.load >= load_threshold
            or len(self.task_queue) >= queue_threshold
            or self.numberofconnectedusers >= queue_threshold
        )
    def attach(self,simulator):
        self.simulator=simulator
        self.agent = Agent(algorithm = self.simulator.alg,learning_arguments = self.simulator.learning_arguments,numberofservers  = self.simulator.S,numberofservices = self.simulator.Q,max_cpu_cycles = self.simulator.max_cpu_cycles,max_data_length=self.simulator.max_data_length,filename_png=None)
        
        # Initialize GCN
        self.task_gcn = TaskGCN(self.numberofservices, gcn_paramaters['layers'], gcn_paramaters['output_dim'], dropout=gcn_paramaters['dropout'])

        self.gcn_optimizer = torch.optim.Adam(self.task_gcn.parameters(), lr=0.01)

    def update_weights(self, client_state_dict, coeff):
        # Get the server's current model state_dict
        server_state_dict = self.agent.agent.TrainNet.model.state_dict()
        
        # Create a new state_dict to store the updated (averaged) weights
        averaged_state_dict = {}
        
        # Iterate over the parameters and perform weighted averaging
        for key in server_state_dict.keys():
            server_param = server_state_dict[key]
            client_param = client_state_dict[key].to(server_param.device)
            
            # Compute the weighted average
            averaged_param = (1 - coeff) * server_param + coeff * client_param
            
            # Store the averaged parameter
            averaged_state_dict[key] = averaged_param
        
        # Load the averaged weights into the server's model
        self.agent.agent.TrainNet.model.load_state_dict(averaged_state_dict)
        
        # Update the server's target network if applicable
        #self.agent.agent.update_target_model()

    def add_task(self,task: Task,time):
        """add a task to the task queue of the server.

        Parameters
        ----------
            task : Task
                The task that will be added to the task queue
            time : int
                The time slot when the task is appended to the queue

        Returns
        -------
        None

        """
        self.task_queue.append(task)

        task.result.waiting_time.set_start(time)
        #print(f"Task added to server {self.id}. New task_queue size: {len(self.task_queue)}")


    def execute_task(self,task):
        self.servers_with_service = [server for server in self.simulator.servers.values()  if task.service in server.services]
        step_now = max(1, getattr(self.simulator, 'time_step', 0) + 1)
        svc_names = getattr(self.simulator, 'input_dict', {}).get('service_short_names', {})
        idle_ttl = int(getattr(self.simulator, 'input_dict', {}).get('service_idle_ttl', 3))
        if task.service in self.services:
            alpha = 0 #service is provided
            self.statistic['service required counter'][0]+=1
            serviceloadingcost = 0
            if task.service > 0:
                self.service_last_used[task.service] = step_now
        else:
            alpha = 1 #service is not provided -> xóa dịch vụ rỗi và tải dịch vụ cần dùng từ Cloud
            self.statistic['service required counter'][1]+=1
            if len(self.servers_with_service) == 0:
                serviceloadingcost = 1.0/self.rate_to_cloud
            else:
                serviceloadingcost = min([self.simulator.between_server_costs[server.id,self.id] for server in self.servers_with_service])
            # Evict idle/LRU service when server is at capacity C=2 and download requested service from Cloud
            if task.service > 0 and self.capacity > 0:
                active = [s for s in self.services if s > 0]
                evicted = None
                if len(active) >= self.capacity:
                    # Prefer evicting a service idle >= idle_ttl, else least recently used
                    idle_candidates = [s for s in active if (step_now - self.service_last_used.get(s, 0)) >= idle_ttl]
                    pool = idle_candidates if idle_candidates else active
                    evicted = min(pool, key=lambda s: self.service_last_used.get(s, 0))
                    self.services.remove(evicted)
                    self.service_last_used.pop(evicted, None)
                if task.service not in self.services:
                    self.services.append(task.service)
                self.service_last_used[task.service] = step_now
                # Sync server_service_info matrix (only changed slots)
                if hasattr(self.simulator, 'server_service_info'):
                    if evicted and 1 <= evicted <= self.numberofservices:
                        self.simulator.server_service_info[self.id, evicted - 1] = 0
                    if 1 <= task.service <= self.numberofservices:
                        self.simulator.server_service_info[self.id, task.service - 1] = 1
                req_name = svc_names.get(task.service, f"S{task.service}")
                ev_name = svc_names.get(evicted, f"S{evicted}") if evicted else None
                msg = f"SV{self.id} xóa {ev_name} (rỗi), tải {req_name} từ Cloud" if ev_name else f"SV{self.id} tải {req_name} từ Cloud"
                self.cloud_events.append({"server_id": self.id, "evicted": ev_name, "loaded": req_name, "msg": msg})
        task.assigned_server = self.id
        # Cộng dồn tải động thực tế khi nhiều xe cùng offload vào 1 server
        self.dynamic_load += task.cpu_cycle / (10**6)
        self.load = self.base_load + self.dynamic_load
        task.result.waiting_latency = (self.load * (10**6)) / self.frequency
        task.result.pred_latency = task.result.pred_latency #assigned before
        task.result.service_latency = alpha *self.simulator.service_data_length[task.service]  * serviceloadingcost
        task.result.computing_latency = task.cpu_cycle / self.frequency
        task.result.finish_time = task.result.pred_latency + task.result.data_transfer_latency + task.result.service_latency + task.result.computing_latency+ task.result.waiting_latency
        task.done = True
        self.numberofconnectedusers = max(0, self.numberofconnectedusers - 1)
        min_peer_cost = min(
            (self.simulator.between_server_costs[server.id, self.id] for server in self.servers_with_service),
            default=float("inf"),
        )
        self.simulator.broker.caching_decisions_update(server=self.id, service=task.service, cost=min(1.0 / self.rate_to_cloud, min_peer_cost))

    def run(self):
        self.time_step += 1
        #start_time = time.time()  # Start time for the iteration
        while(self.simulator.notcomplete):
            yield self.env.timeout(1)
                #print(f"Task run on server {self.id}. New task_queue size: {len(self.task_queue)}")
                
        
        #end_time = time.time()  # End time for the iteration
        #elapsed_time = end_time - start_time
        #print(f"server Iteration took {elapsed_time:.10f} seconds")
        self.agent.agent.decay_epsilon()  # it is for decrease the epsilon
        if self.time_step % self.simulator.filling_steps == 0:
            self.update_target_model()

        if self.time_step % self.simulator.steps_b_updates == 0:
            self.update_predict_model()
    """                 if (self.file!=None):
                        self.file.write('task: ' +str(m)+'-'+str(tasks[m].task_number) + '\n')
                        self.file.write('assigned server: ' +str(m)+'-'+str(tasks[m].assigned_server) + '\n')
                        self.file.write('pred_latency: '+str(tasks[m].result.pred_latency)+'\n')
                        self.file.write('service_latency: ' + str(tasks[m].result.service_latency) + '\n')
                        self.file.write('data_transfer_latency: ' + str(tasks[m].result.data_transfer_latency) + '\n')
                        self.file.write('computing_latency: ' + str(tasks[m].result.computing_latency)+ '\n')
                        self.file.write('waiting_latency: ' +str(tasks[m].result.waiting_latency) + '\n')
                        self.file.write('finish_time: ' +str(tasks[m].result.finish_time) + '\n#########################################\n')
    """        
        #print('rewards:', rewards)
        #print('done_list:', rewards)
        #print('complete:', complete)
            

    def update_target_model(self):
        self.agent.agent.update_target_model()
    def update_predict_model(self):
        self.agent.agent.replay()
        #self.agent.agent.replay(self.task_gcn,self.gcn_optimizer)
        #self.task_embeddings = self.task_gcn(self.node_features, self.edge_index)
    def estimate_task_latency(self, task, user=None):
        """Ước lượng tổng độ trễ (giây) nếu chạy task trên server này."""
        wait_lat = self.estimated_wait_time()
        comp_lat = task.cpu_cycle / self.frequency
        if task.service in self.services:
            serv_lat = 0.0
        else:
            servers_with = [s for s in self.simulator.servers.values() if task.service in s.services]
            if not servers_with:
                cost = 1.0 / self.rate_to_cloud
            else:
                cost = min(self.simulator.between_server_costs[s.id, self.id] for s in servers_with)
            serv_lat = self.simulator.service_data_length[task.service] * cost
        trans_lat = 0.0
        if user is not None and task.input_data_length > 0:
            trans_lat = task.input_data_length * (
                (1.0 / user.rate_to_gateway) + self.simulator.between_server_costs[user.nearest_server, self.id]
            )
        return wait_lat + comp_lat + serv_lat + trans_lat

    def offloading_desicion(self, observation, task, user=None):
        self.servers_with_service = [server for server in self.simulator.servers.values() if task.service in server.services]
        from dqn import DoubleDuelingDQN
        is_ddqn = isinstance(self.agent.agent.TrainNet, DoubleDuelingDQN)

        if np.random.random() < self.agent.agent.epsilon:
            if is_ddqn:
                # Guided exploration: chọn ngẫu nhiên trong top-2 server có độ trễ ước lượng thấp nhất
                ranked = sorted(
                    range(self.simulator.S),
                    key=lambda sid: self.simulator.servers[sid].estimate_task_latency(task, user),
                )
                return int(np.random.choice(ranked[:min(2, len(ranked))]))
            return np.random.choice(self.agent.agent.TrainNet.num_actions)

        if is_ddqn:
            # Safety-aware action masking: ưu tiên server không bận và đạt ngưỡng độ trễ an toàn
            est_lats = [self.simulator.servers[sid].estimate_task_latency(task, user) for sid in range(self.simulator.S)]
            safe_budget = self.simulator.input_dict.get('max_blindspot_latency', 3.0) * 0.5
            mask = np.array(
                [(not self.simulator.servers[sid].is_busy()) and (est_lats[sid] <= safe_budget) for sid in range(self.simulator.S)],
                dtype=bool,
            )
            if not np.any(mask):
                mask = np.array([not self.simulator.servers[sid].is_busy() for sid in range(self.simulator.S)], dtype=bool)
            if not np.any(mask):
                return int(np.argmin(est_lats))
            return self.agent.agent.TrainNet.get_action(observation, valid_mask=mask)
        return self.agent.agent.TrainNet.get_action(observation)
    