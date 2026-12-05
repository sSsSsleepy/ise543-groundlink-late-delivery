"""Print the state of a pipeline run and of each task.  usage: status.py <pipeline job id> [--errors]"""
import sys
from google.cloud import aiplatform
from gcp_config import PROJECT, REGION
aiplatform.init(project=PROJECT, location=REGION)
job = aiplatform.PipelineJob.get(sys.argv[1])
print("state:", job.state.name, "| created", job.create_time.strftime("%H:%M:%S"), "| updated", job.update_time.strftime("%H:%M:%S"))
for t in sorted(job.task_details, key=lambda t: t.create_time):
    dur = (t.end_time - t.start_time).total_seconds() if t.end_time and t.start_time else None
    print("  %-34s %-12s %s" % (t.task_name, t.state.name, ("%.0fs" % dur) if dur else ""))
    if "--errors" in sys.argv and t.error and t.error.message:
        print("     ERROR:", t.error.message[:1500])
