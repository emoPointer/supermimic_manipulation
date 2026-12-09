"""What every task is built from: the task record, parts, placement sampling and the environment factory.

Modules: task (`Task` and the state helpers tasks are written with), parts (parts.json + STL to geoms and
entities), cad (the part generator, asset-prep extra), placement (collision-free random layouts), make
(`make_env`, seeded resets, `camera_images`). The tasks themselves are clab.tasks.<name>; the scripted expert is
clab.expert.

    from clab.env.make import make_env
    from clab.env.task import Task
"""
