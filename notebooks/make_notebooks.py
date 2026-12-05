"""Build and execute the EDA and experiment notebooks on the Workbench instance (they wrap the project scripts)."""
import os as _os  # project root = the repository folder (set GL_ROOT to use another location)
ROOT = (_os.environ.get("GL_ROOT") or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), ".."))).replace("\\", "/").rstrip("/") + "/"
import glob, json, os
import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor
R = ROOT
def build(name, cells):
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3 (ise543 venv)", "language": "python"}
    for kind, src in cells:
        nb.cells.append(nbf.v4.new_markdown_cell(src) if kind == "md" else nbf.v4.new_code_cell(src))
    ExecutePreprocessor(timeout=1800, kernel_name="python3").preprocess(nb, {"metadata": {"path": R + "notebooks"}})
    nbf.write(nb, R + "notebooks/" + name); print("wrote", name)

eda = [("md", "# GroundLink late deliveries - exploratory data analysis\nISE-543 Final Project, Group 7. Runs `src/eda/eda.py` on the Vertex AI Workbench instance and shows its outputs."),
       ("code", "import json, sys\nfrom IPython.display import Image, display\nsys.argv = ['eda.py']\n%run ../src/eda/eda.py"),
       ("code", "T = json.load(open('../out/eda/eda_tables.json'))\nprint('files:', T['files'])\nprint('join:', T['integration'])\nprint('target:', T['target'])\nprint('consistency:', T['consistency'])"),
       ("code", "import pandas as pd\npd.DataFrame(T['missing']).T.query('train_n > 0 or predict_n > 0')"),
       ("code", "pd.DataFrame(T['snapshot_grain']).T"),
       ("code", "pd.DataFrame(T['describe_train']).T")]
for f in sorted(glob.glob(R + "out/eda/fig*.png")):
    eda.append(("md", "### " + os.path.basename(f)))
    eda.append(("code", "display(Image('../out/eda/%s', width=1000))" % os.path.basename(f)))
build("01_eda.ipynb", eda)
exp = [("md", "# GroundLink late deliveries - model experiments\nSummary of the experiment runs (scripts in `src/exp`), read from the saved out-of-fold predictions."),
       ("code", "import pandas as pd\nfrom IPython.display import Image, display\nE = pd.read_csv('../out/model_figs/experiments.csv')\nE[['experiment','family','cv_roc_auc','cv_pr_auc','cv_f1_best','cvhol_roc_auc','cvhol_pr_auc','cvhol_f1_best','bt_roc_auc','bt_pr_auc','bt_f1_best']].round(4)"),
       ("code", "pd.read_csv('../out/history_features.csv').round(4)"),
       ("code", "pd.read_csv('../out/ablate.csv').round(4)")]
for f in sorted(glob.glob(R + "out/model_figs/m*.png")):
    exp.append(("code", "display(Image('../out/model_figs/%s', width=1000))" % os.path.basename(f)))
build("02_model_experiments.ipynb", exp)
