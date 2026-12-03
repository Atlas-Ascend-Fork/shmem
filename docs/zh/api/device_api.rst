DEVICE API
=================================

shmem_device_amo.h
---------------------------------

.. doxygenfile:: shmem_device_amo.h
    :project: ACLSHMEM_CPP_API

shmem_device_cc.h
---------------------------------

.. doxygenfile:: shmem_device_cc.h
    :project: ACLSHMEM_CPP_API

Collective synchronization timeout reporting
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

When configured, the following interfaces detect timeouts in their software
synchronization waits.

* ``aclshmem_sync``, ``aclshmem_sync_all`` and ``aclshmem_team_sync`` require all
  participating AICs and AIVs in a MIX kernel. The threshold applies to the
  collective software waits, including the RoCE team-sync fallback.
* ``aclshmemx_sync_vec`` and ``aclshmemx_sync_vec_all`` require all participating
  AIVs in one UB/HCCS domain. This path uses domain-local synchronization.
* ``aclshmemx_roce_team_sync`` and ``aclshmemx_roce_sync_all`` apply the threshold
  to RoCE team synchronization. For these direct interfaces, one AIV per PE
  calls the operation. The collective fallback selects AIV0 internally.

Full-core and direct RoCE barriers use the threshold during their sync phase.
Their preceding quiet keeps its own completion and error handling.
The deprecated vector barrier aliases call the corresponding vector sync
functions and have the same completion semantics.
Hardware local barriers retain their hardware wait behavior.

Timeout detection is **disabled by default**. Set a positive initialization attribute
``timeout_config.sync_timeout_us`` to configure the threshold in microseconds::

    aclshmemx_init_attr_t attr{};
    // Fill the remaining initialization attributes.
    attr.timeout_config.sync_timeout_us = 5000000; // 5 seconds
    int ret = aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_DEFAULT, &attr);

Zero means unspecified: disable timeout checks before the first successful initialization,
or inherit the effective process value for later instances. Explicit thresholds
must fit in uint32_t: [1, ``ACLSHMEM_SYNC_TIMEOUT_MAX_US``] (UINT32_MAX, approximately
71 minutes 35 seconds). While any instance is
alive, a conflicting explicit threshold returns ``ACLSHMEM_NOT_SUPPORTED``.
Failed initialization does not publish a new value. Finalizing the last instance
restores the disabled default. Set the attribute on every PE and check initialization errors.
The threshold covers the synchronization interfaces listed above and software local
barriers, RoCE synchronization signal waits, and CQ waits reached while submitting
or completing a synchronization signal. Standalone quiet and ordinary point-to-point
operations are not configured by this threshold. With timeout checks disabled,
the original signal polling loop is used,
without failure counters or additional clock reads in that loop. Existing backend
CQ timeouts and error handling remain in effect. Each timed operation selects its
template path on entry; software local barriers within that operation inherit it.
Rebuild the library and device kernels together.

When enabled, timing starts when a core enters the internal collective operation;
its signal waits and internal software local barriers share that start time.
The public interface's preceding local barrier and the local barrier after a RoCE
fallback each use a separate timer when implemented in software. RoCE team-sync
timing starts on the core executing that operation. Thus ``elapsed_us`` measures
the reporting operation's time, not the total duration of the public API call;
the threshold is not a single budget shared by all these operations.
Time is checked every
1024 unsuccessful polls; the internal batch size is not printed. Signal
polling accepts expected or expected + 1 using uint32 arithmetic, before
checking for timeout. The threshold is not a guaranteed upper bound on
detection or host notification latency.

On timeout, the device prints ``SHMEM_SYNC_TIMEOUT`` and executes ``trap()``.
The kernel terminates, including when called through a direct RoCE interface
with an integer return type. For a user kernel or an on-stream call, check
synchronization on the stream that executes the operation. Check the immediate
submission status as well if the on-stream interface returns one.
For blocking Host APIs, check the return value of
``aclshmem_team_sync(team)`` or ``aclshmem_barrier(team)``, using
``ACLSHMEM_TEAM_WORLD`` for a world-team call. These APIs synchronize the
library stream and return ``ACLSHMEM_INNER_ERROR`` on stream execution failure.
The legacy C ``aclshmem_sync``, ``aclshmem_sync_all`` and
``aclshmem_barrier_all`` wrappers return void. The four blocking Python
sync/barrier functions raise ``RuntimeError`` on failure.
Terminate or recreate the affected communication context after a timeout.
Runtime error codes and delivery times depend on the environment.
Reporting is independent of the SHMEM debug logging macro.

.. list-table:: Timeout diagnostic fields
    :header-rows: 1
    :widths: 25 75

    * - Field
      - Meaning
    * - ``instance, team, pe``
      - Instance ID, team handle and reporting world PE within that instance. Non-MULTI_INSTANCE builds report instance 0.
    * - ``core_type, core``
      - 1 = AIV, 2 = AIC, 0 = unknown; core is the logical GetBlockIdx() value, not a physical core ID.
    * - ``algorithm``
      - Internal synchronization diagnostic identifier. A standalone software local barrier reports 0; local barriers within a collective retain its parent identifier. RoCE team synchronization reports 5.
    * - ``phase``
      - 0 = entry local barrier, 1 = synchronization generation publication barrier, 2 = end-of-phase local barrier, 3 = send, 4 = signal wait, 5 = RoCE CQ wait.
    * - ``generation, round, slot``
      - Team synchronization generation, internal round (starting at 0) and signal-pool slot.
    * - ``peer``
      - World PE being waited for or sent to.
    * - ``expected, observed``
      - Expected and observed signal values; a RoCE CQ wait reports its target and completion progress instead.
    * - ``elapsed_us, timeout_us``
      - Time since this core entered the reporting timed operation and the configured threshold, in microseconds. Separate outer software local barriers have their own start times.
    * - ``wait_core, local_round``
      - Logical AIV being waited for and local dissemination round in a software local barrier. The local barrier reports its own world PE in peer. Generation may be unknown before it is published. Round identifies an internal synchronization step.

RoCE synchronization reports these additional fields:

.. list-table:: RoCE timeout diagnostic fields
    :header-rows: 1
    :widths: 25 75

    * - Field
      - Meaning
    * - ``qp, qp_peer``
      - Local QP index and its remote world PE. These can differ from the incoming signal peer.
    * - ``submitted, completed``
      - Submission producer position and completion progress reported by the backend. These are queue positions, not byte counts.
    * - ``cq_target``
      - Completion position currently awaited; -1 if no CQ target has been recorded.

Unavailable or inapplicable fields are -1.
The following log is illustrative, not an actual fault-test record.
PE0/AIV1 is waiting for PE1, whose signal is still 0 instead of 1.

.. code-block:: text

    SHMEM_SYNC_TIMEOUT instance=0 team=0 pe=0 core_type=1 core=1 algorithm=3 phase=4 generation=1 round=0 slot=0 peer=1 wait_core=-1 local_round=-1 expected=1 observed=0 elapsed_us=60000508 timeout_us=60000000

.. important::

    Time checks require software polling to continue. They cannot interrupt
    blocked memory accesses, hardware event waits or hardware
    ``AscendC::SyncAll`` barriers. Software local barrier tests do not
    establish timeout coverage for hardware local barriers. The threshold covers
    RoCE team synchronization, including the fallback selected internally by the
    collective interfaces, and its software signal/CQ polling. It does not
    interrupt a blocked RDMA submission or hardware wait. Standalone quiet and
    ordinary point-to-point waits retain their existing behavior. With checks
    disabled, existing backend CQ timeouts and error handling remain in effect.

Data-plane cost and performance validation
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

With checks disabled, operation entry still reads the timeout configuration from
the current instance's private GM context and dispatches the template path.
Outer software local barriers and the internal collective or RoCE team-sync can
perform separate reads and dispatches. Hardware local barriers take a different
path. The disabled signal loop adds no failure counter or timeout clock check;
this does not imply that the complete public API has zero additional cost.

With checks enabled, each timed operation initializes a context, updates diagnostic
fields and counts unsuccessful polls. Every 1024 unsuccessful polls it reads the
device clock and compares elapsed time with the threshold. RoCE signal submission
and completion paths also pass that context through software queue waits.
Ordinary point-to-point operations pass no timeout context; elimination of their
additional branches depends on target compilation and must be checked in generated
code before claiming zero overhead.

Each instance stores the configuration in a private device context trailer
containing the existing quiet state and the timeout value; the public device state
layout is unchanged. Library and device kernels must be rebuilt together.

Functional UT results do not establish latency overhead or device register usage.
No performance comparison for this revision is available. A comparison should use
the same hardware, SDK, build options, PE/core counts and workload for the baseline,
checks-disabled and checks-enabled builds, and report latency distributions.
Software/hardware local barriers and direct/fallback RoCE paths require separate
coverage. Code size and register usage require target compiler evidence; unavailable
paths must be recorded as unverified.

shmem_device_mo.h
---------------------------------

.. doxygenfile:: shmem_device_mo.h
    :project: ACLSHMEM_CPP_API

shmem_device_p2p_sync.h
---------------------------------

.. doxygenfile:: shmem_device_p2p_sync.h
    :project: ACLSHMEM_CPP_API

shmem_device_rma.h
---------------------------------

.. doxygenfile:: gm2gm/shmem_device_rma.h
    :project: ACLSHMEM_CPP_API

.. doxygenfile:: ub2gm/shmem_device_rma.h
    :project: ACLSHMEM_CPP_API

.. doxygenfile:: ub2gm/engine/shmem_device_mte.h
    :project: ACLSHMEM_CPP_API

.. doxygenfile:: gm2gm/engine/shmem_device_mte.h
    :project: ACLSHMEM_CPP_API

.. doxygenfile:: gm2gm/engine/shmem_device_rdma.h
    :project: ACLSHMEM_CPP_API

.. doxygenfile:: gm2gm/engine/shmem_device_sdma.h
    :project: ACLSHMEM_CPP_API

UDMA put interfaces transfer at most 256 MB
(256 * 1024 * 1024 bytes) per asynchronous put request. The
``elem_size`` parameter is an element count, so the transferred byte
size is ``elem_size * sizeof(T)``. For larger data, split the operation
into multiple UDMA put requests whose byte size does not exceed 256 MB,
then use the matching completion or synchronization interface, such as
``aclshmemx_udma_quiet(pe)`` or the documented signal protocol, before
reading destination data or reusing buffers whose contents must remain
stable.

.. doxygenfile:: gm2gm/engine/shmem_device_udma.h
    :project: ACLSHMEM_CPP_API

shmem_device_so.h
---------------------------------

.. doxygenfile:: shmem_device_so.h
    :project: ACLSHMEM_CPP_API

shmem_device_team.h
---------------------------------

.. doxygenfile:: shmem_device_team.h
    :project: ACLSHMEM_CPP_API
