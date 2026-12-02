from lib import error_probability


USER = "taco-luvrs"
IP = "35.3.2.154"
URL = f"{USER}@{IP}"

"""
    submit [--total-ticks N] [--only NAME,NAME] [--symbols K,K]   the design table on stdin (best_params.md format)
    submit --symbols 0,2 ...                      only these QPSK states alpha*i^k (here BPSK: +alpha, -alpha); default all four
    jobs                                          your jobs
    status [JOB]                                  one job (default: your newest)
    fetch [JOB]                                   the job's counts.csv, as a tar stream on stdout
    help

e.g. from their computer:
    ssh rushil@lab-pc submit --total-ticks 1000 < best_params.md
    ssh rushil@lab-pc status
    ssh rushil@lab-pc fetch > job.tar

Collaborators get the counts and nothing else (owner, 2026-10-16): no log, no
compiled trees, no per-design JSON (bin lengths, HA9, shot length), and
`status` says only which designs are done -- never why one was skipped.
"""

