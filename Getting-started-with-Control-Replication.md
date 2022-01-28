# Introduction

Consider the scenario where a task `T` is running on one controller process and launching work to `N` workers. If we execute the same program under control replication mode, a separate copy of `T` will run on each of the `N` worker processes (called "shards"), so every process now knows the full amount of work that would be launched across the machine, and can mask-out the work that would normally be assigned to it. Essentially, a normal sequential program is executed in MPI/SPMD-style, with the goal of reducing synchronization and runtime overhead.

# Replicability

Note that `T`'s execution will be duplicated `N` times, so to guarantee correctness you need to ensure that `T` cannot produce different results on different processes/nodes, and the outside world cannot distinguish whether the code ran once or `N` times. Such a task is called "replicable" (the actual definition of replicability is a little more relaxed, see [the DCR paper](https://legion.stanford.edu/publications/#dcr2021) for details, but the stricter property will suffice for this article).

* It is safe for `T` to perform any deterministic operation without side effects, e.g. arithmetic computations.
* It is safe to perform calls to the Legion API, since the runtime executing on each process will intercept these calls and mask out the parts that correspond to the current shard.
* It is generally unsafe to perform operations like I/O and RNG. Such operations can still happen on tasks launched by `T`, or through specialized replication-aware operations like `IndexAttach`.
* It may be unsafe to use data structures such as hash tables, that do not guarantee iteration order, depending on how exactly the data structure is used. For example, launching a sub-task only if an element is present in the hash table is fine, but iterating over a hash table and launching a task for each element is not, since different copies of `T` on different processes might iterate over elements in a different order.

You can run your program with `-lg:safe_ctrlrepl 1` to ask the runtime to perform (expensive) checks that will detect violations of this property. If you are programming in Regent, the compiler will (conservatively) check this property if you add `__demand(__replicable)` to the top of the task.

# Activating control replication

* Change to the `control_replication` Legion branch.
* Choose the task `T` that you want to replicate. This will most often be the top-level task.
* Verify that `T` is replicable (see discussion above).
* When registering task `T` declare it as replicable: `<top-task-variant>.set_replicable()`.

The following steps are optional but recommended, if you want to get the full benefits of control replication:

* Create and register a custom mapper.
* Use your custom mapper when launching `T`, and when launching any task within `T`.
* Set `replicate=true` in `select_task_options` for `T` in your mapper.
* Implement `map_replicate_task` in your mapper, which decides how to instantiate shards. Different ranks/nodes can be assigned different numbers of shards, and not every rank/node must be assigned a shard. The most common configuration is 1 shard per rank and 1 rank per node.
* Create and register a `ShardingFunctor`. This code will select, for each task launched, which shard will execute it.
* Implement `select_sharding_functor` in your mapper, to pick which sharding functor will be used for each task launch.

Now if you perform an index launch within `T`, instead of having one process distribute the entire launch space in `slice_task`, each shard will first apply the sharding functor to select the points it's responsible for, then it will get a local `slice_task` callback to (locally) distribute those point tasks.

# Other tips

* If you use `printf` for console printing inside `T` then the output will be duplicated `N` times. Use `LEGION_PRINT_ONCE` instead.