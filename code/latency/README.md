# Measure inference time for the 25 model implementations

Start with `child` in [run_unified_latency.py](run_unified_latency.py) to see what goes inside the timer. The [timing plan](latency_plan.json) specifies one fixed synthetic input of shape `[1, 1, 1000]`, 50 warm-up calls and 200 timed forward passes per model. CUDA synchronization includes GPU execution time. Model construction and input transfer occur before timing begins. [Section 4.5](https://www.mdpi.com/1424-8220/26/24/7848/pdf#page=40) · [Table A7, p. 57](https://www.mdpi.com/1424-8220/26/24/7848/pdf#page=57)

Repeating the measurements requires a CUDA GPU, the external model implementations and the study checkpoints. [test_latency.py](test_latency.py) checks the timing protocol using the Python standard library.
