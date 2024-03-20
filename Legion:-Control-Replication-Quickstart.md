## Introduction

Control replication is an optimization that makes implicitly parallel execution in Legion dramatically more scalable, by *control replicating* the execution of a task $T$ (usually the top-level task).

Consider the non-control-replicated scenario where $T$ is running on one controller process and launching work to $N$ workers. The process running $T$ becomes a bottleneck because $T$ has to issue work to all $N$ worker processes. If $T$ launches $S$ subtasks, then $T$ generally has to send $\mathcal{O}(S)$ messages to the $N$ workers to notify them of the work they need to perform. (Usually $S = \mathcal{O}(N)$.)

When we execute the same program under control replication mode, a separate copy of $T$ will run on each of the $N$ worker processes (called *shards*). Every process now launches the same tasks. However, each shard only *executes* the tasks that will run locally: that is, each shard runs $S/N$ of the total amount of work. Thus the program *appears* to be running once, even though $T$ is actually being executed on all the processes.

If this gets confusing, it might help to remember the following distinction:

 * In *replicated* execution, $T$ simply runs $N$ times. Thus the total number of subtasks is $SN$.
 * In *control replicated* execution, $T$ runs $N$ times but the subtasks are divided between the $N$ workers. Thus the total number of subtasks is $S$, just like a normal, non-control-replicated execution.

(Legion supports both these modes, but most users are only interested in control replication, so for the remainder of this article we will only consider that mode.)

## Control Replicability

Note that $T$ itself will be executed $N$ times, so to guarantee correctness you need to ensure that each copy of $T$ launches the same set of subtasks $S$ (otherwise the execution would be inconsistent). We call this *replicability*: if $T$ can be safely control replicated, we say that $T$ is *replicable*. A list of the requirements on replicable tasks is provided below; this list is stricter than necessarily but sufficient for a basic understanding. For the actual definition of replicability is a little more relaxed, see [the DCR paper](https://legion.stanford.edu/publications/#dcr2021).

* It is safe for $T$ to perform any deterministic operation without side effects, e.g. arithmetic computations.
* It is safe to perform calls to the Legion API, since the runtime executing on each process will intercept these calls and mask out the parts that correspond to the current shard.
* It is generally unsafe to perform operations like I/O and RNG (unless the RNG is deterministic and is seeded in a deterministic way, and the number of calls into the RNG is deterministic). Such operations can still happen in the subtasks $S$ launched by $T$, or through specialized replication-aware operations like `IndexAttach`.
* It may be unsafe to use data structures such as hash tables, that do not guarantee iteration order, depending on how exactly the data structure is used. For example, launching a subtask only if an element is present in the hash table is fine, but iterating over a hash table and launching a task for each element is not, since different copies of $T$ on different processes might iterate over elements in a different order (again, unless the hash table is deterministic).

You can run your program with `-lg:safe_ctrlrepl 1` to ask the runtime to perform (expensive) checks that will detect violations of this property. (Some additional checks are enabled if you instead pass `-lg:safe_ctrlrepl 2`.)

## Activating Control Replication in Legion

* Choose the task $T$ that you want to replicate. This will most often be the top-level task.
* Verify that $T$ is replicable (see discussion above).
* When registering task $T$ declare it as replicable: `<top-task-variant>.set_replicable()`.

The following steps are optional but recommended, if you want to get the full benefits of control replication:

* Create and register a custom mapper.
* Use your custom mapper when launching $T$, and when launching any subtask $S$ within $T$.
* Set `replicate=true` in `select_task_options` for $T$ in your mapper.
* Implement `replicate_task` in your mapper, which decides how to instantiate shards. Different ranks/nodes can be assigned different numbers of shards, and not every rank/node must be assigned a shard. The most common configuration is 1 shard per rank and 1 rank per node.
* Create and register a `ShardingFunctor`. This code will select, for each subtask $S$, which shard will execute it.
* Implement `select_sharding_functor` in your mapper, to pick which sharding functor will be used for each task launch.

Now if you perform an index launch within $T$, instead of having one process distribute the entire launch space in `slice_task`, each shard will first apply the sharding functor to select the points it's responsible for, then it will get a local `slice_task` callback to (locally) distribute those point tasks.

## Activating Control Replication in Regent

Regent automatically checks every task to see if it is replicable, and marks the task as such. If you wish to ensure that a task is replicable, you may add the annotation `__demand(__replicable)` to the top of the task. Note that this does not change the compiler analysis in any way, but throws an error is the marked task is not in fact replicable. It is recommended to mark your top-level task with this annotation so that you can catch any potential replicability failures at compile time.

Otherwise, the mapping advice above generally applies to Regent programs as well.

## Other tips

* If you use `printf` for console printing inside $T$ then the output will be duplicated $N$ times. Use `LEGION_PRINT_ONCE` instead.