HOST API
=================================

shmem_host_init.h
---------------------------------

.. doxygenfile:: shmem_host_init.h
    :project: ACLSHMEM_CPP_API

Synchronization timeout configuration
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Set ``attr.timeout_config.sync_timeout_us`` before SHMEM initialization.
``aclshmem_timeout_config_t`` is a separate 64-byte structure appended to
``aclshmemx_init_attr_t``. Value-initialize the attributes to set its
``struct_size`` to ``sizeof(aclshmem_timeout_config_t)`` and zero its 14 reserved
slots. Do not overwrite ``option_attr.version``: it identifies the outer layout.
Unknown layouts, unsupported ``struct_size`` values, or nonzero reserved slots
are rejected with ``ACLSHMEM_INVALID_PARAM``. The existing optional attributes
and runtime configuration retain their offsets. On supported 64-bit platforms, the current outer structure is 512 bytes with
8-byte alignment. Its final 33 ``uint64_t`` reserved slots (264 bytes) must
remain zero; existing fields retain their offsets. The layout marker is
``0x00030200`` (format 3). The library also accepts the historical 120-byte
layout and the format-2 184-byte layout without reading their missing tail
fields. Format 2 carries runtime_config, including the SDMA, UDMA, and RDMA
QP count requests and the upstream sparse QP configuration pointers. Its remaining 8 reserved
words must be zero. Set an explicit timeout only through the format-3 timeout_config.
Build applications and device kernels with the corresponding library headers.
The unit is microseconds. Zero means unspecified: disable timeout checks for the first instance, or
inherit the frozen value for subsequent instances.
The uint32_t field accepts explicit values in [1, ``ACLSHMEM_SYNC_TIMEOUT_MAX_US``]
(UINT32_MAX microseconds, approximately 71 minutes 35 seconds). A conflicting
explicit value while any instance is alive returns ``ACLSHMEM_NOT_SUPPORTED``.
Failed initialization leaves the effective configuration unchanged; finalizing
the last instance restores the disabled default. The setting covers collective synchronization,
software local barriers, and RoCE team synchronization (including the collective
fallback and its software signal/CQ polling). It does not configure standalone
quiet or ordinary point-to-point waits::

    aclshmemx_init_attr_t attr{};
    // Fill the remaining initialization attributes.
    attr.timeout_config.sync_timeout_us = 5000000; // 5 seconds
    int ret = aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_DEFAULT, &attr);

shmem_log.h
---------------------------------

.. doxygenfile:: shmem_log.h
    :project: ACLSHMEM_CPP_API

shmem_host_heap.h
---------------------------------

.. doxygenfile:: shmem_host_heap.h
    :project: ACLSHMEM_CPP_API

shmem_host_rma.h
---------------------------------

.. doxygenfile:: shmem_host_rma.h
    :project: ACLSHMEM_CPP_API

shmem_host_cc.h
---------------------------------

.. doxygenfile:: shmem_host_cc.h
    :project: ACLSHMEM_CPP_API

shmem_host_p2p_sync.h
---------------------------------

.. doxygenfile:: shmem_host_p2p_sync.h
    :project: ACLSHMEM_CPP_API

shmem_host_so.h
---------------------------------

.. doxygenfile:: shmem_host_so.h
    :project: ACLSHMEM_CPP_API

shmem_host_team.h
---------------------------------

.. doxygenfile:: shmem_host_team.h
    :project: ACLSHMEM_CPP_API
