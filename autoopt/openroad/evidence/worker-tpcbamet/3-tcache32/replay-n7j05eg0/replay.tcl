set_thread_count 2
set_debug_level DRT autotuner 1
set replay_start [clock microseconds]
detailed_route_run_worker -dump_dir $::env(DRT_DUMP_PATH) -worker_dir $::env(DRT_WORKER_NAME) -drc_rpt $::env(DRT_DRC_PATH)
puts "WORKER_COMMAND_US [expr {[clock microseconds]-$replay_start}]"
puts "WORKER_REPLAY_RETURNED"
