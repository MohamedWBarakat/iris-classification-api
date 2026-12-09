"""Train once, verify the artifact, then serve the frozen model."""
import hashlib
import json
from pathlib import Path
import platform
import joblib
import numpy as np
import sklearn
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEATURES=("sepal_length_cm","sepal_width_cm","petal_length_cm","petal_width_cm")
ARTIFACTS=Path(__file__).resolve().parent/"artifacts"
SCHEMA_VERSION="1.0"

def fit_classifier():
    iris=load_iris()
    train,test=train_test_split(np.arange(150),test_size=.2,random_state=42,stratify=iris.target)
    classifier=make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000))
    classifier.fit(iris.data[train],iris.target[train])
    return classifier,iris.target_names,iris.data[test],iris.target[test]

def train_artifact(directory=ARTIFACTS):
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    classifier,species,test_x,test_y=fit_classifier()
    iris=load_iris()
    train,test=train_test_split(np.arange(150),test_size=.2,random_state=42,stratify=iris.target)
    scaler=classifier.named_steps["standardscaler"]
    scaled=scaler.transform(iris.data[train])
    neighbors=NearestNeighbors(n_neighbors=6).fit(scaled)
    # Sixth neighbour of a training point excludes itself; inference uses fifth.
    threshold=float(np.quantile(neighbors.kneighbors(scaled)[0][:,-1],.99))
    neighbors.set_params(n_neighbors=5)
    bundle={"classifier":classifier,"species":list(species),"neighbors":neighbors,"support_threshold":threshold}
    joblib.dump(bundle,directory/"model.joblib")
    fingerprint=hashlib.sha256(np.column_stack([iris.data,iris.target]).tobytes()).hexdigest()
    artifact_hash=hashlib.sha256((directory/"model.joblib").read_bytes()).hexdigest()
    version=hashlib.sha256((artifact_hash+SCHEMA_VERSION).encode()).hexdigest()[:12]
    distance=neighbors.kneighbors(scaler.transform(test_x))[0][:,-1]
    mm=neighbors.kneighbors(scaler.transform(test_x*10))[0][:,-1]
    metadata={"model_version":"iris-logreg-"+version,"schema_version":SCHEMA_VERSION,"units":"centimetres",
              "features":list(FEATURES),"artifact_sha256":artifact_hash,
              "training_rows":120,"test_rows":30,"seed":42,"data_sha256":fingerprint,
              "correct":int((classifier.predict(test_x)==test_y).sum()),
              "support_check":{"method":"Fifth-neighbour distance in training-scaled feature space",
                               "threshold":threshold,"threshold_source":"99th percentile training leave-one-out distances",
                               "heldout_flagged":int((distance>threshold).sum()),"heldout_total":30,
                               "millimetre_stress_flagged":int((mm>threshold).sum()),"stress_total":30,
                               "limits":"This stress test measures a 10× units mistake, not general out-of-distribution detection."},
              "runtime":{"python":platform.python_version(),"scikit_learn":sklearn.__version__,"numpy":np.__version__}}
    (directory/"metadata.json").write_text(json.dumps(metadata,indent=2,allow_nan=False))
    return metadata

def load_artifact(directory=ARTIFACTS):
    directory=Path(directory)
    try:
        metadata=json.loads((directory/"metadata.json").read_text())
        path=directory/"model.joblib"
        if hashlib.sha256(path.read_bytes()).hexdigest()!=metadata["artifact_sha256"]:
            raise RuntimeError("Model checksum does not match metadata. Rebuild with python model.py.")
        if metadata["schema_version"]!=SCHEMA_VERSION or metadata["features"]!=list(FEATURES):
            raise RuntimeError("Model input contract does not match the API.")
        if metadata["runtime"]["scikit_learn"]!=sklearn.__version__:
            raise RuntimeError("Use the pinned scikit-learn version or rebuild with python model.py.")
        return joblib.load(path),metadata
    except FileNotFoundError as error:
        raise RuntimeError("Model artifact is missing. Run python model.py before starting the service.") from error

if __name__=="__main__":print(json.dumps(train_artifact(),indent=2))
