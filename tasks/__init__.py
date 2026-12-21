"""
Decentralized task allocation system.

Provides distributed task allocation using auction-based protocols
without a permanent central allocator.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any, Callable
from enum import Enum
import numpy as np
from numpy.typing import NDArray
import time

from communication import MessageType


class TaskStatus(Enum):
    UNASSIGNED = "unassigned"
    BIDDING = "bidding"
    ASSIGNED = "assigned"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class Task:
    """A task to be allocated to robots."""
    task_id: str
    position: NDArray              # World position of task
    task_type: str = "generic"     # e.g., "navigate", "explore", "inspect"
    priority: float = 1.0          # Higher = more important
    required_capabilities: List[str] = field(default_factory=list)
    status: TaskStatus = TaskStatus.UNASSIGNED
    assigned_robot: Optional[int] = None
    created_time: float = field(default_factory=time.time)
    assigned_time: Optional[float] = None
    completed_time: Optional[float] = None
    payload: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Bid:
    """A bid from a robot for a task."""
    task_id: str
    robot_id: int
    cost: float                    # Lower = better
    position: NDArray              # Robot's current position
    timestamp: float
    capabilities: List[str] = field(default_factory=list)
    bid_id: str = ""
    
    def __post_init__(self):
        if not self.bid_id:
            self.bid_id = f"{self.task_id}_{self.robot_id}_{int(self.timestamp*1000)}"


class AuctionState:
    """State of an ongoing auction for a task."""
    def __init__(self, task: Task, auction_timeout: float = 5.0, current_time: float = 0.0, initiator: int = None):
        self.task = task
        self.bids: List[Bid] = []
        self.start_time = current_time
        self.auction_timeout = auction_timeout
        self.resolved = False
        self.winner: Optional[Bid] = None
        self.initiator = initiator  # Robot ID that started the auction
        
    def add_bid(self, bid: Bid, current_time: float) -> bool:
        """Add a bid if auction is still open."""
        if self.resolved or current_time - self.start_time > self.auction_timeout:
            return False
        # Check if robot already bid
        if any(b.robot_id == bid.robot_id for b in self.bids):
            return False
        self.bids.append(bid)
        return True
    
    def is_expired(self, current_time: float) -> bool:
        return current_time - self.start_time > self.auction_timeout
    
    def resolve(self) -> Optional[Bid]:
        """Resolve auction and return winner."""
        if self.resolved:
            return self.winner
            
        self.resolved = True
        if not self.bids:
            return None
            
        # Winner is lowest cost
        self.winner = min(self.bids, key=lambda b: b.cost)
        return self.winner


class DecentralizedTaskAllocator:
    """
    Decentralized task allocation using local auctions.
    
    Each robot can initiate auctions for tasks it discovers.
    Robots bid on tasks based on their local cost estimates.
    Auctions resolve locally without permanent central allocator.
    """
    
    def __init__(self, robot_id: int, comm, position_provider: Callable[[], NDArray],
                 config: Optional[Dict[str, Any]] = None):
        self.robot_id = robot_id
        self.comm = comm
        self.position_provider = position_provider
        self.config = config or {}
        
        # Local task registry
        self.local_tasks: Dict[str, Task] = {}
        self.active_auctions: Dict[str, AuctionState] = {}
        self.my_bids: Dict[str, Bid] = {}
        self.assigned_tasks: Dict[str, Task] = {}
        
        # Parameters
        self.auction_timeout = self.config.get('auction_timeout', 5.0)
        self.bid_validity = self.config.get('bid_validity', 10.0)
        self.reauction_interval = self.config.get('reauction_interval', 30.0)
        
        # Capabilities
        self.capabilities = self.config.get('capabilities', ['navigate'])
        
        # Register message handlers
        self._register_handlers()
        
    def _register_handlers(self):
        """Register communication handlers."""
        self.comm.register_handler(MessageType.BID, self._handle_bid)
        self.comm.register_handler(MessageType.TASK_ASSIGN, self._handle_task_assign)
        self.comm.register_handler(MessageType.TASK_COMPLETE, self._handle_task_complete)
        self.comm.register_handler(MessageType.TASK_RELEASE, self._handle_task_release)
        
    def discover_task(self, task_id: str, position: NDArray, task_type: str = "generic",
                      priority: float = 1.0, payload: Optional[Dict] = None) -> Task:
        """Discover a new task and initiate auction."""
        task = Task(
            task_id=task_id,
            position=position,
            task_type=task_type,
            priority=priority,
            payload=payload or {}
        )
        self.local_tasks[task_id] = task
        self._start_auction(task)
        return task
    
    def _start_auction(self, task: Task, current_time: float = 0.0):
        """Start an auction for a task."""
        if task.task_id in self.active_auctions:
            return
            
        auction = AuctionState(task, self.auction_timeout, current_time, initiator=self.robot_id)
        self.active_auctions[task.task_id] = auction
        task.status = TaskStatus.BIDDING
        
        # Self-bid
        self._place_bid(task, current_time)
        
        # Broadcast auction start
        self._broadcast_auction_start(task)
        
    def _place_bid(self, task: Task, current_time: float = 0.0):
        """Calculate and place a bid for a task."""
        pos = self.position_provider()
        dist = np.linalg.norm(pos - task.position)
        
        # Simple cost: distance + capability penalty
        cost = dist * 1.0
        missing_caps = set(task.required_capabilities) - set(self.capabilities)
        cost += len(missing_caps) * 10.0
        
        bid = Bid(
            task_id=task.task_id,
            robot_id=self.robot_id,
            cost=cost,
            position=pos,
            timestamp=current_time,
            capabilities=self.capabilities
        )
        
        # Add to local auction
        if task.task_id in self.active_auctions:
            self.active_auctions[task.task_id].add_bid(bid, current_time)
        self.my_bids[task.task_id] = bid
        
        # Broadcast bid
        self.comm.send_bid(task.task_id, cost, task.position)
        
    def _broadcast_auction_start(self, task: Task):
        """Broadcast auction start to other robots."""
        self.comm.broadcast(MessageType.TASK_ASSIGN, {
            'auction_start': True,
            'task_id': task.task_id,
            'position': task.position.tolist(),
            'task_type': task.task_type,
            'priority': task.priority,
            'required_capabilities': task.required_capabilities,
            'initiator': self.robot_id
        })
        
    def _handle_bid(self, message, current_time: float = 0.0):
        """Handle incoming bid from another robot."""
        payload = message.payload
        task_id = payload.get('task_id')
        
        if task_id not in self.active_auctions:
            return
            
        bid = Bid(
            task_id=task_id,
            robot_id=message.sender_id,
            cost=payload.get('cost', float('inf')),
            position=np.array(payload.get('position', [0, 0])),
            timestamp=payload.get('timestamp', current_time),
            capabilities=payload.get('capabilities', [])
        )
        
        self.active_auctions[task_id].add_bid(bid, current_time)
        
    def _handle_task_assign(self, message, current_time: float = 0.0):
        """Handle task assignment message."""
        payload = message.payload
        task_id = payload.get('task_id')
        
        # Check if this is an auction start
        if payload.get('auction_start', False):
            # Another robot started auction
            task = Task(
                task_id=task_id,
                position=np.array(payload.get('position', [0, 0])),
                task_type=payload.get('task_type', 'generic'),
                priority=payload.get('priority', 1.0),
                required_capabilities=payload.get('required_capabilities', [])
            )
            self.local_tasks[task_id] = task
            # Store initiator so only they resolve the auction
            initiator = payload.get('initiator', -1)
            self.active_auctions[task_id] = AuctionState(task, self.auction_timeout, current_time, initiator=initiator)
            self._place_bid(task, current_time)
            return
            
        # Direct assignment
        assigned_robot = payload.get('assigned_robot')
        if assigned_robot == self.robot_id:
            task = self.local_tasks.get(task_id)
            if task:
                task.status = TaskStatus.ASSIGNED
                task.assigned_robot = self.robot_id
                task.assigned_time = current_time
                self.assigned_tasks[task_id] = task
                self.active_auctions.pop(task_id, None)
                # Set goal on our controller
                if hasattr(self, 'controller') and self.controller is not None:
                    self.controller.set_goal(task.position)
                
    def _handle_task_complete(self, message, current_time: float = 0.0):
        """Handle task completion notification."""
        payload = message.payload
        task_id = payload.get('task_id')
        
        if task_id in self.assigned_tasks:
            task = self.assigned_tasks[task_id]
            task.status = TaskStatus.COMPLETED
            task.completed_time = current_time
            
        if task_id in self.active_auctions:
            self.active_auctions.pop(task_id)
        if task_id in self.my_bids:
            self.my_bids.pop(task_id)
            
    def _handle_task_release(self, message, current_time: float = 0.0):
        """Handle task release (robot giving up task)."""
        payload = message.payload
        task_id = payload.get('task_id')
        
        if task_id in self.assigned_tasks:
            task = self.assigned_tasks.pop(task_id)
            task.status = TaskStatus.UNASSIGNED
            task.assigned_robot = None
            self._start_auction(task, current_time)  # Re-auction
            
    def update(self, current_time: float = 0.0):
        """Update task allocator - check timeouts, resolve auctions."""
        # Resolve expired auctions (only initiator resolves)
        expired = []
        for task_id, auction in self.active_auctions.items():
            if auction.is_expired(current_time) and not auction.resolved:
                # Only the auction initiator resolves the auction
                if auction.initiator == self.robot_id:
                    winner = auction.resolve()
                    if winner:
                        self._assign_task(auction.task, winner)
                    else:
                        # No bids, keep task unassigned or re-auction
                        auction.task.status = TaskStatus.UNASSIGNED
                expired.append(task_id)
                
        for task_id in expired:
            self.active_auctions.pop(task_id, None)
            
        # Check for stale bids
        stale = []
        for task_id, bid in self.my_bids.items():
            if current_time - bid.timestamp > self.bid_validity:
                stale.append(task_id)
        for task_id in stale:
            self.my_bids.pop(task_id, None)
            
    def _assign_task(self, task: Task, winner: Bid):
        """Assign task to winning robot."""
        task.status = TaskStatus.ASSIGNED
        task.assigned_robot = winner.robot_id
        task.assigned_time = time.time()
        
        # Only the winning robot adds to assigned_tasks and sets goal
        if winner.robot_id == self.robot_id:
            self.assigned_tasks[task.task_id] = task
            # Set goal on our controller
            if hasattr(self, 'controller') and self.controller is not None:
                self.controller.set_goal(task.position)
        
        # Broadcast assignment
        self.comm.send_task_assignment(task.task_id, winner.robot_id, 
                                       task.position, winner.robot_id)
        
    def _handle_task_complete(self, message):
        """Handle task completion."""
        task_id = message.payload.get('task_id')
        if task_id in self.assigned_tasks:
            task = self.assigned_tasks.pop(task_id)
            task.status = TaskStatus.COMPLETED
            task.completed_time = time.time()
        self.active_auctions.pop(task_id, None)
        self.my_bids.pop(task_id, None)
        
    def _handle_task_release(self, message):
        """Handle task release."""
        task_id = message.payload.get('task_id')
        if task_id in self.assigned_tasks:
            task = self.assigned_tasks.pop(task_id)
            task.status = TaskStatus.UNASSIGNED
            task.assigned_robot = None
            self._start_auction(task)
            
    def get_available_tasks(self) -> List[Task]:
        """Get list of unassigned tasks."""
        return [t for t in self.local_tasks.values() 
                if t.status == TaskStatus.UNASSIGNED]
                
    def get_my_tasks(self) -> List[Task]:
        """Get tasks assigned to this robot."""
        return list(self.assigned_tasks.values())
    
    def complete_current_task(self, task_id: str):
        """Mark current task as complete."""
        if task_id in self.assigned_tasks:
            task = self.assigned_tasks[task_id]
            task.status = TaskStatus.COMPLETED
            task.completed_time = time.time()
            self.assigned_tasks.pop(task_id)
            
            # Broadcast completion
            self.comm.broadcast(MessageType.TASK_COMPLETE, {
                'task_id': task_id,
                'robot_id': self.robot_id
            })
            
    def release_task(self, task_id: str):
        """Release a task (give it up)."""
        if task_id in self.assigned_tasks:
            task = self.assigned_tasks.pop(task_id)
            task.status = TaskStatus.UNASSIGNED
            task.assigned_robot = None
            
            # Broadcast release
            self.comm.broadcast(MessageType.TASK_RELEASE, {
                'task_id': task_id,
                'robot_id': self.robot_id
            })
            
    def get_allocation_stats(self) -> Dict[str, Any]:
        """Get allocation statistics."""
        return {
            'active_auctions': len(self.active_auctions),
            'assigned_tasks': len(self.assigned_tasks),
            'discovered_tasks': len(self.local_tasks),
            'my_bids': len(self.my_bids),
            'capabilities': self.capabilities
        }


class CentralizedTaskAllocator:
    """
    Centralized task allocator for comparison/baseline.
    
    Uses global knowledge to compute optimal or greedy assignments.
    """
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}
        self.tasks: Dict[str, Task] = {}
        self.robot_positions: Dict[int, NDArray] = {}
        self.robot_capabilities: Dict[int, List[str]] = {}
        
    def update_robot(self, robot_id: int, position: NDArray, capabilities: List[str]):
        self.robot_positions[robot_id] = position
        self.robot_capabilities[robot_id] = capabilities
        
    def add_task(self, task: Task):
        self.tasks[task.task_id] = task
        
    def allocate_greedy(self) -> Dict[str, int]:
        """Greedy closest-first assignment."""
        assignments = {}
        available_robots = set(self.robot_positions.keys())
        
        # Sort tasks by priority
        sorted_tasks = sorted(self.tasks.values(), key=lambda t: -t.priority)
        
        for task in sorted_tasks:
            if task.status != TaskStatus.UNASSIGNED:
                continue
                
            best_robot = None
            best_cost = float('inf')
            
            for robot_id in available_robots:
                pos = self.robot_positions[robot_id]
                caps = self.robot_capabilities.get(robot_id, [])
                
                # Check capabilities
                if not set(task.required_capabilities).issubset(set(caps)):
                    continue
                    
                cost = np.linalg.norm(pos - task.position)
                if cost < best_cost:
                    best_cost = cost
                    best_robot = robot_id
                    
            if best_robot is not None:
                assignments[task.task_id] = best_robot
                available_robots.remove(best_robot)
                task.status = TaskStatus.ASSIGNED
                task.assigned_robot = best_robot
                
        return assignments
    
    def allocate_hungarian(self) -> Dict[str, int]:
        """Optimal assignment using Hungarian algorithm (requires scipy)."""
        try:
            from scipy.optimize import linear_sum_assignment
        except ImportError:
            return self.allocate_greedy()
            
        robot_ids = list(self.robot_positions.keys())
        task_ids = [t.task_id for t in self.tasks.values() 
                   if t.status == TaskStatus.UNASSIGNED]
        
        if not robot_ids or not task_ids:
            return {}
            
        # Build cost matrix
        n_robots = len(robot_ids)
        n_tasks = len(task_ids)
        cost_matrix = np.full((n_robots, n_tasks), 1e6)
        
        for i, robot_id in enumerate(robot_ids):
            pos = self.robot_positions[robot_id]
            caps = self.robot_capabilities.get(robot_id, [])
            for j, task_id in enumerate(task_ids):
                task = self.tasks[task_id]
                if not set(task.required_capabilities).issubset(set(caps)):
                    continue
                cost = np.linalg.norm(pos - task.position)
                cost_matrix[i, j] = cost
                
        # Hungarian algorithm
        row_ind, col_ind = linear_sum_assignment(cost_matrix)
        
        assignments = {}
        for r, c in zip(row_ind, col_ind):
            if cost_matrix[r, c] < 1e6:
                robot_id = robot_ids[r]
                task_id = task_ids[c]
                assignments[task_id] = robot_id
                self.tasks[task_id].status = TaskStatus.ASSIGNED
                self.tasks[task_id].assigned_robot = robot_id
                
        return assignments