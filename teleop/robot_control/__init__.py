import importlib

ROBOTS = ("ver3", "g1")


def load_robot(name):
    return importlib.import_module(f"robot_control.robot_{name}")
