import numpy as np

from src.simulator.disturbance import draw_disturbance


FEATURES = (
    "link_snr", "packet_delivery", "end_to_end_delay", "throughput", "route_hops",
    "cpu_load", "memory_use", "recognition_fps", "sensor_snr", "queue_backlog",
    "remaining_charge", "node_survival", "discharge_rate", "motor_temperature_rise", "voltage_drop",
)
FEATURES_ZH = (
    "链路信噪比", "数据包投递率", "端到端时延", "信道吞吐量", "路由跳数",
    "CPU 负载率", "内存占用率", "目标识别帧率", "传感器信噪比", "任务队列积压度",
    "集群平均剩余电量", "节点存活率", "放电速率", "电机温升", "电池输出电压降",
)
HEALTH_DIRECTIONS = np.array([1, 1, -1, 1, -1, -1, -1, 1, 1, -1, 1, 1, -1, -1, -1])
SUBSYSTEMS = ("communication", "computing", "energy")
ACTIVITY_SUBSYSTEMS = (("communication",), ("computing", "energy"), ("communication", "computing"))


def three_states(values, thresholds):
    high, low = thresholds
    return np.where(values >= high, 0, np.where(values >= low, 1, 2)).astype(np.int8)


def simulate(seed, scenario, horizon, regions, thresholds, group_size=5, regime_thresholds=(0.74, 0.40)):
    if horizon < 25 or regions < 1 or group_size not in (4, 5):
        raise ValueError("horizon >= 25, regions >= 1 and group_size in {4, 5} are required")
    for bounds in (thresholds, regime_thresholds):
        if len(bounds) != 2 or not 0 < bounds[1] < bounds[0] < 1:
            raise ValueError("State thresholds must be ordered and lie inside (0, 1)")
    rng = np.random.default_rng(seed)
    incident = draw_disturbance(rng, horizon, scenario)
    background = rng.normal(0, 0.031, size=incident.stress.shape)
    baseline = rng.uniform(0.86, 0.99, size=3)
    health = np.clip(baseline - incident.stress + background, 0.025, 1)
    comm, compute, energy = health.T
    # Link budget, service queue, and power proxies in dimensionless simulator units.
    path_quality = rng.uniform(0.96, 1.04)
    snr = (0.55 + 3.0 * comm) * path_quality
    delivery = 0.22 + 0.75 * comm
    delay_log = 4.0 - 2.9 * comm
    bandwidth = 10 * np.log1p(snr)
    queue = np.zeros(horizon)
    temperature = np.zeros(horizon)
    draw = 1.0 - energy
    for t in range(horizon):
        previous = queue[t - 1] if t else 0
        queue[t] = min(1.0, 0.20 * previous + max(0, (0.90 - compute[t])))
        carry = temperature[t - 1] if t else draw[0]
        temperature[t] = 0.10 * carry + 0.90 * draw[t]
    reserve = 1.0 - np.cumsum(draw) * 0.0009
    voltage_drop = draw * (1.05 - 0.10 * reserve)
    memory = 0.82 * (1 - compute) + 0.18 * queue
    sensors = np.column_stack((
        (snr - 0.55) / 3.0, (delivery - 0.22) / 0.75, (delay_log - 1.1) / 2.9,
        (bandwidth - 10 * np.log1p(0.55)) / (10 * np.log1p(3.55) - 10 * np.log1p(0.55)),
        1 - comm, 1 - compute, memory, compute, np.sqrt(compute), queue / 1.25,
        energy * reserve, energy, draw, temperature, voltage_drop,
    ))
    sensors += rng.normal(0, 0.092, size=sensors.shape)
    sensors = np.clip(sensors, 0.002, 0.998)
    sensors[:, 2] = np.expm1(1.0 + 4.1 * sensors[:, 2])
    if group_size == 4:
        sensors = sensors[:, [0, 1, 2, 3, 5, 6, 7, 8, 10, 11, 12, 13]]

    # Count covered regions and their successful reports independently of all DBN labels.
    coverage = rng.random((horizon, regions)) < ((0.24 + 0.75 * compute) * (0.28 + 0.71 * energy))[:, None]
    recovered_reports = rng.random((horizon, regions)) < delivery[:, None]
    # The binomial counts planning requests served within one simulated deadline.
    on_time = 0.17 + 0.82 * np.minimum(comm, compute)
    planning = rng.binomial(regions, on_time) / regions
    distribution = rng.binomial(regions, delivery) / regions
    activity = np.column_stack((distribution, coverage.mean(axis=1), planning))
    truth = (coverage & recovered_reports).mean(axis=1)
    return {
        "X_raw": sensors, "activity_rates": activity,
        "A_labels": three_states(activity, thresholds), "C_labels": three_states(truth, thresholds),
        "F_true": truth, "regime_labels": three_states(health, regime_thresholds),
        "t_d": incident.start, "t_r": incident.recovery, "t_0": incident.start - 1,
        "scenario": scenario,
    }
