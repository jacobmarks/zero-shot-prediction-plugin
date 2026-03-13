"""Zero Shot Detection.

| Copyright 2017-2023, Voxel51, Inc.
| `voxel51.com <https://voxel51.com/>`_
|
"""

from importlib.metadata import version as _get_version
from importlib.util import find_spec

from PIL import Image

import fiftyone as fo
import fiftyone.zoo as foz
from fiftyone.core.models import Model

YOLO_WORLD_PRETRAINS = (
    "yolov8s-world",
    "yolov8s-worldv2",
    "yolov8m-world",
    "yolov8m-worldv2",
    "yolov8l-world",
    "yolov8l-worldv2",
    "yolov8x-world",
    "yolov8x-worldv2",
)

B = "yoloe-{}{}-seg"
sz = "nsmlx"

YOLOE_PRETRAINS = (
    *[B.format("v8", e) for e in sz[1:-1]],
    *[B.format("11", e) for e in sz[1:-1]],
    *[B.format("26", e) for e in sz],
)


class OwlViTZeroShotModel(Model):
    def __init__(self, config):
        self.checkpoint = "google/owlvit-base-patch32"

        self.candidate_labels = config.get("categories", None)

        from transformers import pipeline

        self.model = pipeline(
            model=self.checkpoint, task="zero-shot-object-detection"
        )

    @property
    def media_type(self):
        return "image"

    def predict(self, args):
        image = Image.fromarray(args)
        predictions = self._predict(image)
        return predictions

    def _predict(self, image):
        raw_predictions = self.model(
            image, candidate_labels=self.candidate_labels
        )

        size = image.size
        w, h = size[0], size[1]

        detections = []
        for prediction in raw_predictions:
            score, box = prediction["score"], prediction["box"]
            bounding_box = [
                box["xmin"] / w,
                box["ymin"] / h,
                box["xmax"] / w,
                box["ymax"] / h,
            ]
            ### constrain bounding box to [0, 1]
            bounding_box[0] = max(0, bounding_box[0])
            bounding_box[1] = max(0, bounding_box[1])
            bounding_box[2] = min(1, bounding_box[2])
            bounding_box[3] = min(1, bounding_box[3])

            ### convert to (x, y, w, h)
            bounding_box[2] = bounding_box[2] - bounding_box[0]
            bounding_box[3] = bounding_box[3] - bounding_box[1]

            label = prediction["label"]

            detection = fo.Detection(
                label=label,
                bounding_box=bounding_box,
                confidence=score,
            )
            detections.append(detection)

        return fo.Detections(detections=detections)

    def predict_all(self, samples, args):
        pass


def OwlViT_activator():
    return find_spec("transformers") is not None


def GroundingDINO(config):
    classes = config.get("categories", None)
    model = foz.load_zoo_model(
        "zero-shot-detection-transformer-torch",
        name_or_path="IDEA-Research/grounding-dino-tiny",
        classes=classes,
    )
    return model


def GroundingDINO_activator():
    if find_spec("transformers") is None:
        return False
    required_version = "4.40.0"
    installed_version = _get_version("transformers")
    if installed_version < required_version:
        return False

    required_fiftyone_version = "0.24.0"
    installed_fiftyone_version = _get_version("fiftyone")
    if installed_fiftyone_version < required_fiftyone_version:
        return False

    return True


def YOLOWorldModel(config):
    classes = config.get("categories", None)
    pretrained = config.get("pretrained", "yolov8l-world")
    if "v2" in pretrained:
        from ultralytics import YOLO

        model = YOLO(pretrained + ".pt")
        model.set_classes(classes)
        import fiftyone.utils.ultralytics as fouu

        model = fouu.convert_ultralytics_model(model)
    else:
        model = foz.load_zoo_model(pretrained + "-torch", classes=classes)
    return model


def YOLOWorld_activator():
    if find_spec("ultralytics") is None:
        return False
    required_version = "8.1.42"
    installed_version = _get_version("ultralytics")
    return installed_version >= required_version


def YOLOEModel(config):
    classes = config.get("categories", None)
    pretrained = config.get("pretrained", "yoloe-11l-seg")
    from ultralytics import YOLOE

    model = YOLOE(pretrained + ".pt")
    model.set_classes(classes)
    import fiftyone.utils.ultralytics as fouu

    return fouu.convert_ultralytics_model(model)


def YOLOE_activator():
    if find_spec("ultralytics") is None:
        return False
    if _get_version("ultralytics") < "8.3.0":
        return False
    try:
        from ultralytics import YOLOE  # noqa: F401

        return True
    except ImportError:
        return False


def build_detection_models_dict():
    dms = {}

    if YOLOWorld_activator():
        dms["YOLO-World"] = {
            "activator": YOLOWorld_activator,
            "model": YOLOWorldModel,
            "submodels": YOLO_WORLD_PRETRAINS,
            "name": "YOLO-World",
        }

    if YOLOE_activator():
        dms["YOLOE"] = {
            "activator": YOLOE_activator,
            "model": YOLOEModel,
            "submodels": YOLOE_PRETRAINS,
            "name": "YOLOE",
        }

    if OwlViT_activator():
        dms["OwlViT"] = {
            "activator": OwlViT_activator,
            "model": OwlViTZeroShotModel,
            "submodels": None,
            "name": "OwlViT",
        }

    if GroundingDINO_activator():
        dms["GroundingDINO"] = {
            "activator": GroundingDINO_activator,
            "model": GroundingDINO,
            "submodels": None,
            "name": "GroundingDINO",
        }

    return dms


DETECTION_MODELS = build_detection_models_dict()


def _get_model(model_name, config):
    return DETECTION_MODELS[model_name]["model"](config)


def run_zero_shot_detection(
    dataset, model_name, label_field, categories, pretrained=None, **kwargs
):
    confidence = kwargs.get("confidence", 0.2)
    config = {"categories": categories, "pretrained": pretrained}
    model = _get_model(model_name, config)
    dataset.apply_model(
        model, label_field=label_field, confidence_thresh=confidence
    )


def build_visual_prompts(sample, prompt_field):
    """Build YOLOE visual prompts from a FiftyOne sample's detections.

    Args:
        sample: a :class:`fiftyone.core.sample.Sample` with detections
        prompt_field: the name of the detection field to use as prompts

    Returns:
        a tuple of (visual_prompts_dict, refer_image_path, id_to_label_dict)
    """
    import numpy as np

    detections = sample[prompt_field]
    if detections is None or len(detections.detections) == 0:
        raise ValueError(
            f"No detections found in field '{prompt_field}' on exemplar sample."
        )

    # NOTE: compute_metadata() persists to the database if not already set
    if sample.metadata is None:
        sample.compute_metadata()

    img_w = sample.metadata.width
    img_h = sample.metadata.height

    label_to_id = {}
    bboxes = []
    cls = []

    for det in detections.detections:
        label = det.label
        if label not in label_to_id:
            label_to_id[label] = len(label_to_id)

        x, y, w, h = det.bounding_box
        x1 = x * img_w
        y1 = y * img_h
        x2 = (x + w) * img_w
        y2 = (y + h) * img_h
        bboxes.append([x1, y1, x2, y2])
        cls.append(label_to_id[label])

    id_to_label = {v: k for k, v in label_to_id.items()}

    visual_prompts = {
        "bboxes": np.array(bboxes),
        "cls": np.array(cls),
    }

    return visual_prompts, sample.filepath, id_to_label


def run_yoloe_visual_prompt_detection(
    target_view,
    pretrained,
    visual_prompts,
    refer_image,
    id_to_label,
    label_field,
    output_type="detection",
    seg_label_field=None,
    confidence=0.2,
):
    """Run YOLOE visual prompt detection on a target view.

    Args:
        target_view: a :class:`fiftyone.core.view.DatasetView` to run inference on
        pretrained: the YOLOE pretrained model name (e.g. "yoloe-11l-seg")
        visual_prompts: dict with "bboxes" and "cls" numpy arrays
        refer_image: path to the exemplar image file
        id_to_label: dict mapping integer class IDs to label strings
        label_field: the field name to store detection results
        output_type: one of "detection", "instance_segmentation", or "both"
        seg_label_field: the field name for instance segmentation (when output_type is "both")
        confidence: confidence threshold (default 0.2)
    """
    from ultralytics import YOLOE
    from ultralytics.models.yolo.yoloe import YOLOEVPSegPredictor
    import fiftyone.utils.ultralytics as fouu

    model = YOLOE(pretrained + ".pt")

    # Collect filepaths for batch inference — VPE from refer_image is
    # computed once and broadcast to all images in a single predict() call.
    filepaths = target_view.values("filepath")

    results = model.predict(
        filepaths,
        refer_image=refer_image,
        visual_prompts=visual_prompts,
        predictor=YOLOEVPSegPredictor,
        conf=confidence,
    )

    for sample, result in zip(
        target_view.iter_samples(autosave=True, progress=True), results
    ):
        # YOLOE VP predict overwrites result.names to generic strings
        # ("object0", "object1", ...). Override with actual label names
        # so that to_detections()/to_instances() resolve labels correctly.
        result.names = id_to_label

        if output_type in ("detection", "both"):
            sample[label_field] = fouu.to_detections(
                result, confidence_thresh=confidence
            )

        if output_type in ("instance_segmentation", "both"):
            field = seg_label_field if output_type == "both" else label_field
            sample[field] = fouu.to_instances(
                result, confidence_thresh=confidence
            )
