"""Prospectively assign immutable path coordinates across qualified devices."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Coordinate:
    prefix: str
    batch: str
    index: int

    @property
    def uid(self):
        return f"{self.prefix}.{self.batch}.{self.index:03}"


def coordinates(G):
    if G not in (32,64,128):
        raise ValueError("Unregistered G")
    return tuple(Coordinate(f"X{x:02}",batch,i) for i in range(G) for x in range(12) for batch in ("A","B"))


def fixed_shards(G, device_ids):
    """Freeze device order before generating; never repartition a live run silently."""
    if not device_ids or len(device_ids)!=len(set(device_ids)):
        raise ValueError("Missing or duplicate qualified devices")
    shards={dev:[] for dev in device_ids}
    for coord in coordinates(G):
        x=int(coord.prefix[1:])
        shards[device_ids[(x+coord.index)%len(device_ids)]].append(coord)
    return shards
