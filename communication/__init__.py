"""
Communication system for decentralized multi-robot coordination.

Provides:
- Message passing between robots
- Configurable communication range, delay, packet loss
- Message types for task allocation, bidding, coordination
- Communication statistics tracking
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any, Callable, Tuple
import numpy as np
from numpy.typing import NDArray
from enum import Enum
import time


class MessageType(Enum):
    """Types of messages in the communication system."""
    # Task allocation
    BID = "bid"
    BID_ACK = "bid_ack"
    TASK_ASSIGN = "task_assign"
    TASK_RELEASE = "task_release"
    TASK_COMPLETE = "task_complete"
    
    # State sharing
    POSE_UPDATE = "pose_update"
    OCCUPANCY_SHARE = "occupancy_share"
    
    # Coordination
    HEARTBEAT = "heartbeat"
    CONFLICT_RESOLVE = "conflict_resolve"
    FORMATION_SYNC = "formation_sync"
    
    # Communication management
    DISCONNECT = "disconnect"
    RECONNECT = "reconnect"


@dataclass
class Message:
    """A message between robots."""
    msg_type: MessageType
    sender_id: int
    receiver_id: int  # -1 for broadcast
    timestamp: float
    payload: Dict[str, Any]
    msg_id: str = ""
    
    def __post_init__(self):
        if not self.msg_id:
            self.msg_id = f"{self.sender_id}_{self.msg_type.value}_{int(self.timestamp*1000)}"
    
    def is_broadcast(self) -> bool:
        return self.receiver_id == -1


@dataclass
class CommunicationConfig:
    """Configuration for communication system."""
    # Range and reliability
    comm_range: float = 5.0           # meters
    packet_loss_prob: float = 0.0     # 0.0 to 1.0
    delay_mean: float = 0.0           # seconds
    delay_std: float = 0.0            # seconds
    
    # Frequency limits
    max_freq: float = 10.0            # Hz max message rate per robot
    max_queue_size: int = 100         # max pending messages per robot
    
    # Behavior
    enable_broadcast: bool = True
    drop_on_queue_full: bool = True
    log_all_messages: bool = False


class CommunicationChannel:
    """
    Simulates robot-to-robot communication with configurable constraints.
    
    Features:
    - Range-limited communication
    - Configurable packet loss
    - Message delay simulation
    - Message queuing and rate limiting
    """
    
    def __init__(self, config: Optional[CommunicationConfig] = None):
        self.config = config or CommunicationConfig()
        
        # Message queues per robot
        self.outgoing_queues: Dict[int, List[Message]] = {}
        self.incoming_queues: Dict[int, List[Message]] = {}
        
        # Delayed message buffer (for simulating delay)
        self.delayed_messages: List[Tuple[float, Message, int]] = []  # (delivery_time, msg, receiver)
        
        # Statistics
        self.stats = {
            'sent': 0,
            'received': 0,
            'dropped': 0,
            'delayed': 0,
            'out_of_range': 0,
            'queue_full': 0,
        }
        
        self.current_time = 0.0
        
    def set_time(self, t: float):
        """Update current simulation time."""
        self.current_time = t
        
    def send(self, message: Message, sender_pos: NDArray, 
             all_robot_positions: Dict[int, NDArray]) -> bool:
        """
        Send a message from a robot.
        
        Args:
            message: The message to send
            sender_pos: Position of sender
            all_robot_positions: Dict of robot_id -> position for all robots
            
        Returns:
            True if message was queued for delivery
        """
        sender_id = message.sender_id
        
        # Check rate limit
        queue = self.outgoing_queues.setdefault(sender_id, [])
        if len(queue) >= self.config.max_queue_size:
            if self.config.drop_on_queue_full:
                self.stats['queue_full'] += 1
                queue.pop(0)  # Drop oldest
            else:
                return False
                
        queue.append(message)
        self.stats['sent'] += 1
        
        # Process delivery immediately or schedule for later
        self._process_delivery(message, sender_pos, all_robot_positions)
        
        return True
    
    def _process_delivery(self, message: Message, sender_pos: NDArray,
                          all_robot_positions: Dict[int, NDArray]):
        """Process message delivery to receivers."""
        receivers = []
        
        if message.is_broadcast():
            # Broadcast to all robots in range
            for robot_id, pos in all_robot_positions.items():
                if robot_id != message.sender_id:
                    dist = np.linalg.norm(pos - sender_pos)
                    if dist <= self.config.comm_range:
                        receivers.append(robot_id)
        else:
            # Unicast to specific robot
            if message.receiver_id in all_robot_positions:
                pos = all_robot_positions[message.receiver_id]
                dist = np.linalg.norm(pos - sender_pos)
                if dist <= self.config.comm_range:
                    receivers.append(message.receiver_id)
                    
        for receiver_id in receivers:
            # Apply packet loss
            if np.random.random() < self.config.packet_loss_prob:
                self.stats['dropped'] += 1
                continue
                
            # Apply delay
            delay = max(0, np.random.normal(self.config.delay_mean, self.config.delay_std))
            if delay > 0:
                delivery_time = self.current_time + delay
                self.delayed_messages.append((delivery_time, message, receiver_id))
                self.stats['delayed'] += 1
            else:
                # Immediate delivery
                self._deliver_immediate(message, receiver_id)
                
    def _deliver_immediate(self, message: Message, receiver_id: int):
        """Deliver message immediately to receiver's queue."""
        queue = self.incoming_queues.setdefault(receiver_id, [])
        if len(queue) < self.config.max_queue_size:
            queue.append(message)
            self.stats['received'] += 1
        else:
            if self.config.drop_on_queue_full:
                self.stats['queue_full'] += 1
                queue.pop(0)
                queue.append(message)
                self.stats['received'] += 1
            
    def update(self):
        """Process delayed messages whose time has come."""
        new_delayed = []
        for delivery_time, message, receiver_id in self.delayed_messages:
            if self.current_time >= delivery_time:
                self._deliver_immediate(message, receiver_id)
            else:
                new_delayed.append((delivery_time, message, receiver_id))
        self.delayed_messages = new_delayed
        
    def receive(self, robot_id: int) -> List[Message]:
        """Get all messages for a robot and clear the queue."""
        messages = self.incoming_queues.get(robot_id, [])
        self.incoming_queues[robot_id] = []
        return messages
    
    def get_stats(self) -> Dict[str, Any]:
        """Get communication statistics."""
        return self.stats.copy()
    
    def reset_stats(self):
        """Reset statistics."""
        for k in self.stats:
            self.stats[k] = 0


class DecentralizedCommunicator:
    """
    High-level communication interface for a robot.
    
    Each robot has its own communicator instance that handles
    sending and receiving messages through the shared channel.
    """
    
    def __init__(self, robot_id: int, channel: CommunicationChannel,
                 position_provider: Callable[[], NDArray],
                 all_positions_provider: Callable[[], Dict[int, NDArray]]):
        self.robot_id = robot_id
        self.channel = channel
        self.position_provider = position_provider
        self.all_positions_provider = all_positions_provider
        
        # Local message handlers
        self.handlers: Dict[MessageType, List[Callable[[Message], None]]] = {}
        
    def send(self, msg_type: MessageType, payload: Dict[str, Any],
             receiver_id: int = -1) -> bool:
        """Send a message."""
        message = Message(
            msg_type=msg_type,
            sender_id=self.robot_id,
            receiver_id=receiver_id,
            timestamp=self.channel.current_time,
            payload=payload
        )
        pos = self.position_provider()
        all_pos = self.all_positions_provider()
        return self.channel.send(message, pos, all_pos)
    
    def broadcast(self, msg_type: MessageType, payload: Dict[str, Any]) -> bool:
        """Broadcast a message to all robots in range."""
        return self.send(msg_type, payload, receiver_id=-1)
    
    def receive(self) -> List[Message]:
        """Receive all pending messages."""
        messages = self.channel.receive(self.robot_id)
        # Dispatch to handlers
        for msg in messages:
            if msg.msg_type in self.handlers:
                for handler in self.handlers[msg.msg_type]:
                    try:
                        handler(msg)
                    except Exception as e:
                        print(f"Handler error for {msg.msg_type}: {e}")
        return messages
    
    def register_handler(self, msg_type: MessageType, handler: Callable[[Message], None]):
        """Register a handler for a message type."""
        if msg_type not in self.handlers:
            self.handlers[msg_type] = []
        self.handlers[msg_type].append(handler)
    
    def send_bid(self, task_id: str, cost: float, task_position: NDArray):
        """Send a bid for a task."""
        return self.broadcast(MessageType.BID, {
            'task_id': task_id,
            'cost': cost,
            'position': task_position.tolist(),
            'robot_id': self.robot_id
        })
    
    def send_task_assignment(self, task_id: str, assigned_robot: int, 
                             position: NDArray, receiver_id: int):
        """Assign a task to a robot."""
        return self.send(MessageType.TASK_ASSIGN, {
            'task_id': task_id,
            'assigned_robot': assigned_robot,
            'position': position.tolist()
        }, receiver_id)
    
    def send_heartbeat(self, state_summary: Dict[str, Any]):
        """Send periodic heartbeat with state info."""
        return self.broadcast(MessageType.HEARTBEAT, {
            'robot_id': self.robot_id,
            'state': state_summary,
            'timestamp': self.channel.current_time
        })


def create_communication_system(num_robots: int, 
                                 config: Optional[CommunicationConfig] = None) -> Tuple[CommunicationChannel, List[DecentralizedCommunicator]]:
    """
    Create a complete communication system for multi-robot simulation.
    
    Returns:
        (channel, list of communicators)
    """
    channel = CommunicationChannel(config)
    communicators = []
    
    # Placeholder position providers - will be set by simulation
    def dummy_pos(): return np.array([0.0, 0.0])
    def dummy_all_pos(): return {}
    
    for i in range(num_robots):
        comm = DecentralizedCommunicator(i, channel, dummy_pos, dummy_all_pos)
        communicators.append(comm)
        
    return channel, communicators