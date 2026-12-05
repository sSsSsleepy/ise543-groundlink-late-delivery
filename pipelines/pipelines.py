"""Training and batch-inference pipelines for Vertex AI Pipelines.

    python pipelines.py compile                 # writes the two pipeline specs (JSON)
    python pipelines.py train [--no-cache]      # submit the training pipeline
    python pipelines.py infer [--no-cache]      # submit the batch-inference pipeline
"""
import sys

from kfp import compiler, dsl

import components as c

from gcp_config import BUCKET, ENDPOINT_NAME, MODEL_NAME, SERVICE_ACCOUNT

PIPELINE_ROOT = f"{BUCKET}/pipeline_root"
RAW = f"{BUCKET}/data/raw"


@dsl.pipeline(name="groundlink-late-delivery-training", description="Integrate, clean, engineer features, backtest, train, register and deploy the late-delivery model")
def training_pipeline(project: str = c.PROJECT, location: str = c.REGION, shipments_uri: str = f"{RAW}/shipment_summary_train.csv", conditions_uri: str = f"{RAW}/dispatch_conditions_train.csv",
                      model_display_name: str = MODEL_NAME, serving_image: str = c.IMAGE, endpoint_display_name: str = ENDPOINT_NAME, endpoint_machine_type: str = "n1-standard-2",
                      min_holdout_f1: float = 0.45):
    data = c.integrate_data(shipments_uri=shipments_uri, conditions_uri=conditions_uri).set_display_name("Integrate data")
    clean = c.clean_and_validate(joined=data.outputs["joined"]).set_display_name("Clean and validate")
    prep = c.fit_preprocessor(cleaned=clean.outputs["cleaned"]).set_display_name("Fit preprocessor")
    feats = c.engineer_features(cleaned=clean.outputs["cleaned"], preprocessor=prep.outputs["preprocessor"]).set_display_name("Engineer features")
    bt = c.backtest_model(features=feats.outputs["features"]).set_display_name("Backtest and evaluate").set_cpu_limit("8").set_memory_limit("16G")
    with dsl.If(bt.outputs["holdout_f1"] >= min_holdout_f1, name="holdout-f1-gate"):
        final = c.train_final_model(features=feats.outputs["features"], preprocessor=prep.outputs["preprocessor"], backtest=bt.outputs["backtest"]).set_display_name("Train final model").set_cpu_limit("8").set_memory_limit("16G")
        reg = c.register_model(model=final.outputs["model"], project=project, location=location, display_name=model_display_name, serving_image=serving_image).set_display_name("Register model")
        c.deploy_and_smoke_test(model_resource_name=reg.outputs["model_resource_name"], joined=data.outputs["joined"], project=project, location=location,
                                endpoint_display_name=endpoint_display_name, machine_type=endpoint_machine_type).set_display_name("Deploy endpoint and smoke test")


@dsl.pipeline(name="groundlink-late-delivery-batch-inference", description="Score a new shipment batch with the registered model and its stored preprocessing")
def inference_pipeline(project: str = c.PROJECT, location: str = c.REGION, shipments_uri: str = f"{RAW}/shipment_summary_predict.csv", conditions_uri: str = f"{RAW}/dispatch_conditions_predict.csv",
                       model_display_name: str = MODEL_NAME, decision_policy: str = "expected_f1", output_uri: str = f"{BUCKET}/predictions/late_delivery_predictions.csv"):
    mdl = c.resolve_registered_model(project=project, location=location, display_name=model_display_name).set_display_name("Load registered model")
    data = c.integrate_data(shipments_uri=shipments_uri, conditions_uri=conditions_uri).set_display_name("Integrate data")
    clean = c.clean_and_validate(joined=data.outputs["joined"]).set_display_name("Clean and validate")
    feats = c.engineer_features(cleaned=clean.outputs["cleaned"], preprocessor=mdl.outputs["preprocessor"]).set_display_name("Apply stored preprocessing")
    scored = c.batch_predict(features=feats.outputs["features"], model=mdl.outputs["model"], decision_policy=decision_policy).set_display_name("Batch predict")
    c.export_predictions(scored=scored.outputs["scored"], joined=data.outputs["joined"], output_uri=output_uri).set_display_name("Export predictions CSV")


if __name__ == "__main__":
    cmd = sys.argv[1]
    compiler.Compiler().compile(training_pipeline, "training_pipeline.json")
    compiler.Compiler().compile(inference_pipeline, "inference_pipeline.json")
    if cmd in ("train", "infer"):
        from google.cloud import aiplatform

        aiplatform.init(project=c.PROJECT, location=c.REGION, staging_bucket=BUCKET)
        spec, name = ("training_pipeline.json", "groundlink-training") if cmd == "train" else ("inference_pipeline.json", "groundlink-batch-inference")
        job = aiplatform.PipelineJob(display_name=name, template_path=spec, pipeline_root=PIPELINE_ROOT, enable_caching="--no-cache" not in sys.argv)
        job.submit(service_account=SERVICE_ACCOUNT)
        print("submitted:", job.resource_name)
        print("console:", job._dashboard_uri())
