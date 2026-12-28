from dataclasses import dataclass, field
from datetime import datetime

# From the least to the most urgent.
PRIORITIES = ["low", "normal", "high", "urgent"]


@dataclass
class Ticket:
    id: int
    customer: str
    subject: str
    created: datetime
    priority: str = "normal"
    tags: list = field(default_factory=list)
