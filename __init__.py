"""Zero Shot Prediction plugin.

| Copyright 2017-2023, Voxel51, Inc.
| `voxel51.com <https://voxel51.com/>`_
|
"""

import os
import base64

import fiftyone as fo
from fiftyone.core.utils import add_sys_path
import fiftyone.operators as foo
from fiftyone.operators import types

with add_sys_path(os.path.dirname(os.path.abspath(__file__))):
    # pylint: disable=no-name-in-module,import-error
    from classification import (
        run_zero_shot_classification,
        CLASSIFICATION_MODELS,
    )
    from detection import (
        run_zero_shot_detection,
        DETECTION_MODELS,
        YOLOE_PRETRAINS,
        YOLOE_activator,
        build_visual_prompts,
        run_yoloe_visual_prompt_detection,
    )
    from instance_segmentation import (
        run_zero_shot_instance_segmentation,
        INSTANCE_SEGMENTATION_MODELS,
    )
    from semantic_segmentation import (
        run_zero_shot_semantic_segmentation,
        SEMANTIC_SEGMENTATION_MODELS,
    )


ZERO_SHOT_TASKS = (
    "classification",
    "detection",
    "instance_segmentation",
    "semantic_segmentation",
)


MODEL_LISTS = {
    "classification": CLASSIFICATION_MODELS,
    "detection": DETECTION_MODELS,
    "instance_segmentation": INSTANCE_SEGMENTATION_MODELS,
    "semantic_segmentation": SEMANTIC_SEGMENTATION_MODELS,
}


def _format_submodel_name(submodel):
    if type(submodel) == str:
        return submodel
    return f"{submodel[0]}|{submodel[1]}"


def _format_submodel_label(submodel):
    if type(submodel) == str:
        return submodel.split(".")[0]
    pretrain = submodel[0].split("/")[-1]
    arch = submodel[1]

    arch_string = f"Architecture: {arch}"
    _pt = pretrain and pretrain != "openai"
    pretrain_string = f" | Pretrained: {pretrain}" if _pt else ""
    return f"{arch_string}{pretrain_string}"


def _execution_mode(ctx, inputs):
    delegate = ctx.params.get("delegate", False)

    if delegate:
        description = "Uncheck this box to execute the operation immediately"
    else:
        description = "Check this box to delegate execution of this task"

    inputs.bool(
        "delegate",
        default=False,
        required=True,
        label="Delegate execution?",
        description=description,
        view=types.CheckboxView(),
    )

    if delegate:
        inputs.view(
            "notice",
            types.Notice(
                label=(
                    "You've chosen delegated execution. Note that you must "
                    "have a delegated operation service running in order for "
                    "this task to be processed. See "
                    "https://docs.voxel51.com/plugins/index.html#operators "
                    "for more information"
                )
            ),
        )


def _get_active_models(task):
    ams = []
    for element in MODEL_LISTS[task].values():
        if element["activator"]():
            ams.append(element["name"])
    return ams


def _get_labels(ctx):
    if ctx.params.get("label_input_choices", False) == "direct":
        labels = ctx.params.get("labels", "")
        return [label.strip() for label in labels.split(",")]
    else:
        labels_file = ctx.params.get("labels_file", None).strip()
        if "," in labels_file:
            lf = labels_file.split(",")[1]
        else:
            lf = labels_file
        decoded_bytes = base64.b64decode(lf)
        labels = decoded_bytes.decode("utf-8")
        return [label.strip() for label in labels.split("\n")]


TASK_TO_FUNCTION = {
    "classification": run_zero_shot_classification,
    "detection": run_zero_shot_detection,
    "instance_segmentation": run_zero_shot_instance_segmentation,
    "semantic_segmentation": run_zero_shot_semantic_segmentation,
}


def run_zero_shot_task(
    dataset,
    task,
    model_name,
    label_field,
    categories,
    architecture,
    pretrained,
    confidence=0.2,
):
    return TASK_TO_FUNCTION[task](
        dataset,
        model_name,
        label_field,
        categories,
        architecture=architecture,
        pretrained=pretrained,
        confidence=confidence,
    )


def _model_name_to_field_name(model_name):
    fn = (
        model_name.lower()
        .replace(" ", "_")
        .replace("_+", "")
        .replace("-", "")
        .split("(")[0]
        .strip()
    )
    if fn[-1] == "_":
        fn = fn[:-1]
    return fn


def _handle_model_choice_inputs(ctx, inputs, chosen_task):
    active_models = _get_active_models(chosen_task)

    if len(active_models) == 0:
        inputs.str(
            "no_models_warning",
            view=types.Warning(
                label="No Models Found",
                description="No models were found for the selected task. Please install the required libraries.",
            ),
        )
        return types.Property(inputs)

    ct_label = (
        "Segmentation"
        if "segment" in chosen_task
        else chosen_task.capitalize()
    )
    model_dropdown_label = f"{ct_label} Model"
    model_dropdown = types.Dropdown(label=model_dropdown_label)
    for model in active_models:
        model_dropdown.add_choice(model, label=model)
    inputs.enum(
        f"model_choice_{chosen_task}",
        model_dropdown.values(),
        default=model_dropdown.choices[0].value,
        view=model_dropdown,
    )

    model_choice = ctx.params.get(
        f"model_choice_{chosen_task}", model_dropdown.choices[0].value
    )
    mc = model_choice.split("(")[0].strip().lower()

    submodels = MODEL_LISTS[chosen_task][model_choice].get("submodels", None)
    if submodels is not None:
        if len(submodels) == 1:
            ctx.params["pretrained"] = submodels[0][0]
            ctx.params["architecture"] = submodels[0][1]
        else:
            submodel_dropdown = types.Dropdown(
                label=f"{chosen_task.capitalize()} Submodel"
            )
            for submodel in submodels:
                submodel_dropdown.add_choice(
                    _format_submodel_name(submodel),
                    label=_format_submodel_label(submodel),
                )
            inputs.enum(
                f"submodel_choice_{chosen_task}_{mc}",
                submodel_dropdown.values(),
                default=submodel_dropdown.choices[0].value,
                view=submodel_dropdown,
            )

            submodel_choice = ctx.params.get(
                f"submodel_choice_{chosen_task}_{model_choice}",
                submodel_dropdown.choices[0].value,
            )

            if "|" in submodel_choice:
                if chosen_task == "instance_segmentation":
                    ctx.params["pretrained"] += submodel_choice.split("|")[0]
                    ctx.params["architecture"] += submodel_choice.split("|")[1]
                else:
                    ctx.params["pretrained"] = submodel_choice.split("|")[0]
                    ctx.params["architecture"] = submodel_choice.split("|")[1]
            else:
                if chosen_task == "instance_segmentation":
                    ctx.params["pretrained"] += submodel_choice
                else:
                    ctx.params["pretrained"] = submodel_choice
                    ctx.params["architecture"] = None


def handle_model_choice_inputs(ctx, inputs, chosen_task):
    if chosen_task == "instance_segmentation":
        _handle_model_choice_inputs(ctx, inputs, "detection")
        if ctx.params.get("pretrained", None) is not None:
            ctx.params["pretrained"] = ctx.params["pretrained"] + " + "
        else:
            ctx.params["pretrained"] = " + "
        if ctx.params.get("architecture", None) is not None:
            ctx.params["architecture"] = ctx.params["architecture"] + " + "
        else:
            ctx.params["architecture"] = " + "
    _handle_model_choice_inputs(ctx, inputs, chosen_task)


class ZeroShotTasks(foo.Operator):
    @property
    def config(self):
        _config = foo.OperatorConfig(
            name="zero_shot_predict",
            label="Perform Zero Shot Prediction",
            dynamic=True,
        )
        _config.icon = "/assets/icon.svg"
        return _config

    def resolve_delegation(self, ctx):
        return ctx.params.get("delegate", False)

    def resolve_input(self, ctx):
        inputs = types.Object()

        radio_choices = types.RadioGroup()
        radio_choices.add_choice("classification", label="Classification")
        radio_choices.add_choice("detection", label="Detection")
        radio_choices.add_choice(
            "instance_segmentation", label="Instance Segmentation"
        )
        radio_choices.add_choice(
            "semantic_segmentation", label="Semantic Segmentation"
        )
        inputs.enum(
            "task_choices",
            radio_choices.values(),
            default=radio_choices.choices[0].value,
            label="Zero Shot Task",
            view=radio_choices,
        )

        chosen_task = ctx.params.get("task_choices", "classification")
        handle_model_choice_inputs(ctx, inputs, chosen_task)
        active_models = _get_active_models(chosen_task)

        if chosen_task in ["detection", "instance_segmentation"]:
            inputs.float(
                "confidence",
                label="Confidence Threshold",
                default=0.2,
                description="The minimum confidence required for a prediction to be included",
            )

        label_input_choices = types.RadioGroup()
        label_input_choices.add_choice("direct", label="Input directly")
        label_input_choices.add_choice("file", label="Input from file")
        inputs.enum(
            "label_input_choices",
            label_input_choices.values(),
            default=label_input_choices.choices[0].value,
            label="Labels",
            view=label_input_choices,
        )

        if ctx.params.get("label_input_choices", "direct") == "direct":
            inputs.str(
                "labels",
                label="Labels",
                description="Enter the names of the classes you wish to generate predictions for, separated by commas",
                required=True,
            )
        else:
            labels_file = types.FileView(label="Labels File")
            inputs.str(
                "labels_file",
                label="Labels File",
                required=True,
                view=labels_file,
            )

        model_name = ctx.params.get(
            f"model_choice_{chosen_task}", active_models[0]
        )
        model_name = model_name.split("(")[0].strip().replace("-", "").lower()
        inputs.str(
            f"label_field_{chosen_task}_{model_name}",
            label="Label Field",
            default=_model_name_to_field_name(model_name),
            description="The field to store the predicted labels in",
            required=True,
        )
        _execution_mode(ctx, inputs)
        inputs.view_target(ctx)
        return types.Property(inputs)

    def execute(self, ctx):
        view = ctx.target_view()
        task = ctx.params.get("task_choices", "classification")
        active_models = _get_active_models(task)
        model_name = ctx.params.get(f"model_choice_{task}", active_models[0])
        mn = model_name.split("(")[0].strip().lower().replace("-", "")
        if task == "instance_segmentation":
            model_name = (
                ctx.params["model_choice_detection"] + " + " + model_name
            )
        categories = _get_labels(ctx)
        label_field = ctx.params.get(f"label_field_{task}_{mn}", mn)
        architecture = ctx.params.get("architecture", None)
        pretrained = ctx.params.get("pretrained", None)
        confidence = ctx.params.get("confidence", 0.2)

        run_zero_shot_task(
            view,
            task,
            model_name,
            label_field,
            categories,
            architecture,
            pretrained,
            confidence=confidence,
        )
        ctx.ops.reload_dataset()


### Common input control flow for all tasks
def _input_control_flow(ctx, task):
    inputs = types.Object()
    active_models = _get_active_models(task)
    if len(active_models) == 0:
        inputs.str(
            "no_models_warning",
            view=types.Warning(
                label="No Models Found",
                description="No models were found for the selected task. Please install the required libraries.",
            ),
        )
        return types.Property(inputs)

    handle_model_choice_inputs(ctx, inputs, task)

    label_input_choices = types.RadioGroup()
    label_input_choices.add_choice("direct", label="Input directly")
    label_input_choices.add_choice("file", label="Input from file")
    inputs.enum(
        "label_input_choices",
        label_input_choices.values(),
        default=label_input_choices.choices[0].value,
        label="Labels",
        view=label_input_choices,
    )

    if task in ["detection", "instance_segmentation"]:
        inputs.float(
            "confidence",
            label="Confidence Threshold",
            default=0.2,
            description="The minimum confidence required for a prediction to be included",
        )

    if ctx.params.get("label_input_choices", False) == "direct":
        inputs.str(
            "labels",
            label="Labels",
            description="Enter the names of the classes you wish to generate predictions for, separated by commas",
            required=True,
        )
    else:
        labels_file = types.FileView(label="Labels File")
        inputs.str(
            "labels_file",
            label="Labels File",
            required=True,
            view=labels_file,
        )

    model_name = ctx.params.get(f"model_choice_{task}", active_models[0])
    mn = model_name.split("(")[0].strip().lower().replace("-", "")
    inputs.str(
        f"label_field_{mn}",
        label="Label Field",
        default=_model_name_to_field_name(model_name),
        description="The field to store the predicted labels in",
        required=True,
    )
    _execution_mode(ctx, inputs)
    inputs.view_target(ctx)
    return inputs


def _execute_control_flow(ctx, task):
    view = ctx.target_view()
    model_name = ctx.params.get(f"model_choice_{task}", "CLIP")
    mn = _model_name_to_field_name(model_name).split("(")[0].strip().lower()
    label_field = ctx.params.get(f"label_field_{mn}", mn)
    if task == "instance_segmentation":
        model_name = ctx.params["model_choice_detection"] + " + " + model_name

    kwargs = {}
    if task in ["detection", "instance_segmentation"]:
        kwargs["confidence"] = ctx.params.get("confidence", 0.2)
    categories = _get_labels(ctx)

    architecture = ctx.params.get("architecture", None)
    pretrained = ctx.params.get("pretrained", None)

    run_zero_shot_task(
        view,
        task,
        model_name,
        label_field,
        categories,
        architecture,
        pretrained,
        **kwargs,
    )
    ctx.ops.reload_dataset()


NAME_TO_TASK = {
    "zero_shot_classify": "classification",
    "zero_shot_detect": "detection",
    "zero_shot_instance_segment": "instance_segmentation",
    "zero_shot_semantic_segment": "semantic_segmentation",
}


def _format_model_name(model_name):
    return (
        model_name.lower().replace(" ", "").replace("_", "").replace("-", "")
    )


def _match_model_name(model_name, model_names):
    for name in model_names:
        if _format_model_name(name) == _format_model_name(model_name):
            return name
    raise ValueError(
        f"Model name {model_name} not found. Use one of {model_names}"
    )


def _resolve_model_name(task, model_name):
    if model_name is None:
        return list(MODEL_LISTS[task].keys())[0]
    elif model_name not in MODEL_LISTS[task]:
        return _match_model_name(model_name, list(MODEL_LISTS[task].keys()))
    return model_name


def _resolve_labels(labels, labels_file):
    if labels is None and labels_file is None:
        raise ValueError("Must provide either labels or labels_file")

    if labels is not None and labels_file is not None:
        raise ValueError("Cannot provide both labels and labels_file")

    if labels is not None and type(labels) == list:
        labels = ", ".join(labels)
    else:
        with open(labels_file, "r") as f:
            labels = [label.strip() for label in f.readlines()]
        labels = ", ".join(labels)

    return labels


def _resolve_label_field(model_name, label_field):
    if label_field is None:
        label_field = _model_name_to_field_name(model_name)
    label_field_name = f"label_field_{_model_name_to_field_name(model_name)}"

    return label_field, label_field_name


def _handle_calling(
    uri,
    sample_collection,
    model_name=None,
    labels=None,
    labels_file=None,
    label_field=None,
    delegate=False,
    confidence=None,
):
    ctx = dict(view=sample_collection.view())

    task = NAME_TO_TASK[uri.split("/")[-1]]

    model_name = _resolve_model_name(task, model_name)
    labels = _resolve_labels(labels, labels_file)

    label_field, label_field_name = _resolve_label_field(
        model_name, label_field
    )

    params = dict(
        label_input_choices="direct",
        delegate=delegate,
        labels=labels,
    )
    if confidence is not None:
        params["confidence"] = confidence
    params[label_field_name] = label_field
    params[f"model_choice_{task}"] = model_name

    return foo.execute_operator(uri, ctx, params=params)


class ZeroShotClassify(foo.Operator):
    @property
    def config(self):
        _config = foo.OperatorConfig(
            name="zero_shot_classify",
            label="Perform Zero Shot Classification",
            dynamic=True,
        )
        _config.icon = "/assets/icon.svg"
        return _config

    def resolve_delegation(self, ctx):
        return ctx.params.get("delegate", False)

    def resolve_input(self, ctx):
        inputs = _input_control_flow(ctx, "classification")
        return types.Property(inputs)

    def execute(self, ctx):
        _execute_control_flow(ctx, "classification")

    def __call__(
        self,
        sample_collection,
        model_name=None,
        labels=None,
        labels_file=None,
        label_field=None,
        delegate=False,
    ):
        return _handle_calling(
            self.uri,
            sample_collection,
            model_name=model_name,
            labels=labels,
            labels_file=labels_file,
            label_field=label_field,
            delegate=delegate,
        )

    def list_models(self):
        return list(MODEL_LISTS["classification"].keys())


class ZeroShotDetect(foo.Operator):
    @property
    def config(self):
        _config = foo.OperatorConfig(
            name="zero_shot_detect",
            label="Perform Zero Shot Detection",
            dynamic=True,
        )
        _config.icon = "/assets/icon.svg"
        return _config

    def resolve_delegation(self, ctx):
        return ctx.params.get("delegate", False)

    def resolve_input(self, ctx):
        inputs = _input_control_flow(ctx, "detection")
        inputs.float(
            "confidence",
            label="Confidence Threshold",
            default=0.2,
            description="The minimum confidence required for a prediction to be included",
        )
        return types.Property(inputs)

    def execute(self, ctx):
        _execute_control_flow(ctx, "detection")

    def __call__(
        self,
        sample_collection,
        model_name=None,
        labels=None,
        labels_file=None,
        label_field=None,
        delegate=False,
        confidence=0.2,
    ):
        return _handle_calling(
            self.uri,
            sample_collection,
            model_name=model_name,
            labels=labels,
            labels_file=labels_file,
            label_field=label_field,
            delegate=delegate,
            confidence=confidence,
        )

    def list_models(self):
        return list(MODEL_LISTS["detection"].keys())


class ZeroShotInstanceSegment(foo.Operator):
    @property
    def config(self):
        _config = foo.OperatorConfig(
            name="zero_shot_instance_segment",
            label="Perform Zero Shot Instance Segmentation",
            dynamic=True,
        )
        _config.icon = "/assets/icon.svg"
        return _config

    def resolve_delegation(self, ctx):
        return ctx.params.get("delegate", False)

    def resolve_input(self, ctx):
        inputs = _input_control_flow(ctx, "instance_segmentation")
        return types.Property(inputs)

    def execute(self, ctx):
        _execute_control_flow(ctx, "instance_segmentation")

    def __call__(
        self,
        sample_collection,
        model_name=None,
        labels=None,
        labels_file=None,
        label_field=None,
        delegate=False,
        confidence=0.2,
    ):
        return _handle_calling(
            self.uri,
            sample_collection,
            model_name=model_name,
            labels=labels,
            labels_file=labels_file,
            label_field=label_field,
            delegate=delegate,
            confidence=confidence,
        )

    def list_models(self):
        return list(MODEL_LISTS["instance_segmentation"].keys())


class ZeroShotSemanticSegment(foo.Operator):
    @property
    def config(self):
        _config = foo.OperatorConfig(
            name="zero_shot_semantic_segment",
            label="Perform Zero Shot Semantic Segmentation",
            dynamic=True,
        )
        _config.icon = "/assets/icon.svg"
        return _config

    def resolve_delegation(self, ctx):
        return ctx.params.get("delegate", False)

    def resolve_input(self, ctx):
        inputs = _input_control_flow(ctx, "semantic_segmentation")
        return types.Property(inputs)

    def execute(self, ctx):
        _execute_control_flow(ctx, "semantic_segmentation")

    def __call__(
        self,
        sample_collection,
        model_name=None,
        labels=None,
        labels_file=None,
        label_field=None,
        delegate=False,
    ):
        return _handle_calling(
            self.uri,
            sample_collection,
            model_name=model_name,
            labels=labels,
            labels_file=labels_file,
            label_field=label_field,
            delegate=delegate,
        )

    def list_models(self):
        return list(MODEL_LISTS["semantic_segmentation"].keys())


class VisualPromptDetect(foo.Operator):
    @property
    def config(self):
        _config = foo.OperatorConfig(
            name="visual_prompt_detect",
            label="Visual Prompt Detection (YOLOE)",
            dynamic=True,
        )
        _config.icon = "/assets/icon.svg"
        return _config

    def resolve_delegation(self, ctx):
        return ctx.params.get("delegate", False)

    def resolve_input(self, ctx):
        inputs = types.Object()

        if not YOLOE_activator():
            inputs.str(
                "no_yoloe_warning",
                view=types.Warning(
                    label="YOLOE Not Available",
                    description=(
                        "YOLOE requires ultralytics with YOLOE support. "
                        "Install with: pip install -U ultralytics"
                    ),
                ),
            )
            return types.Property(inputs)

        # 1. YOLOE submodel picker
        submodel_dropdown = types.Dropdown(label="YOLOE Model")
        for pretrain in YOLOE_PRETRAINS:
            submodel_dropdown.add_choice(pretrain, label=pretrain)
        inputs.enum(
            "yoloe_model",
            submodel_dropdown.values(),
            default=YOLOE_PRETRAINS[0],
            view=submodel_dropdown,
        )

        # 2. Exemplar source
        exemplar_source = types.RadioGroup()
        exemplar_source.add_choice("selected", label="Selected sample")
        exemplar_source.add_choice("sample_id", label="Sample ID")
        exemplar_source.add_choice("saved_view", label="Saved view")
        inputs.enum(
            "exemplar_source",
            exemplar_source.values(),
            default="selected",
            label="Exemplar Source",
            description="How to specify the reference image with visual prompts",
            view=exemplar_source,
        )

        saved_views = ctx.dataset.list_saved_views()

        exemplar_choice = ctx.params.get("exemplar_source", "selected")
        if exemplar_choice == "sample_id":
            inputs.str(
                "exemplar_sample_id",
                label="Exemplar Sample ID",
                description="The ID of the sample to use as the visual prompt exemplar",
                required=True,
            )
        elif exemplar_choice == "saved_view":
            if saved_views:
                sv_dropdown = types.Dropdown(label="Exemplar Saved View")
                for sv in saved_views:
                    sv_dropdown.add_choice(sv, label=sv)
                inputs.enum(
                    "exemplar_saved_view",
                    sv_dropdown.values(),
                    default=sv_dropdown.choices[0].value,
                    view=sv_dropdown,
                )
            else:
                inputs.str(
                    "no_saved_views_warning",
                    view=types.Warning(
                        label="No Saved Views",
                        description="No saved views found on this dataset.",
                    ),
                )

        # 3. Prompt label field

        schema = ctx.dataset.get_field_schema()
        det_fields = [
            k
            for k, v in schema.items()
            if isinstance(v, fo.EmbeddedDocumentField)
            and v.document_type is fo.Detections
        ]
        if det_fields:
            field_dropdown = types.Dropdown(label="Prompt Label Field")
            for f in det_fields:
                field_dropdown.add_choice(f, label=f)
            inputs.enum(
                "prompt_field",
                field_dropdown.values(),
                default=field_dropdown.choices[0].value,
                description="Detection field on the exemplar with reference annotations",
                view=field_dropdown,
            )
        else:
            inputs.str(
                "prompt_field",
                label="Prompt Label Field",
                description="Name of the detection field on the exemplar sample",
                required=True,
            )

        # 4. Inference target
        target_source = types.RadioGroup()
        target_source.add_choice("current_view", label="Current view")
        target_source.add_choice("saved_view", label="Saved view")
        inputs.enum(
            "target_source",
            target_source.values(),
            default="current_view",
            label="Inference Target",
            view=target_source,
        )

        if ctx.params.get("target_source", "current_view") == "saved_view":
            if saved_views:
                tsv_dropdown = types.Dropdown(label="Target Saved View")
                for sv in saved_views:
                    tsv_dropdown.add_choice(sv, label=sv)
                inputs.enum(
                    "target_saved_view",
                    tsv_dropdown.values(),
                    default=tsv_dropdown.choices[0].value,
                    view=tsv_dropdown,
                )

        # 5. Output type
        output_type = types.RadioGroup()
        output_type.add_choice("detection", label="Detection only")
        output_type.add_choice(
            "instance_segmentation", label="Instance segmentation only"
        )
        output_type.add_choice("both", label="Both")
        inputs.enum(
            "output_type",
            output_type.values(),
            default="detection",
            label="Output Type",
            view=output_type,
        )

        # 6. Output label field(s)
        chosen_output = ctx.params.get("output_type", "detection")
        if chosen_output == "instance_segmentation":
            field_desc = "Field to store instance segmentation results"
            field_default = "vp_instances"
        else:
            field_desc = "Field to store detection results"
            field_default = "vp_detections"

        inputs.str(
            "label_field",
            label="Label Field",
            default=field_default,
            description=field_desc,
            required=True,
        )

        if chosen_output == "both":
            inputs.str(
                "seg_label_field",
                label="Segmentation Label Field",
                default="vp_instances",
                description="Field to store instance segmentation results",
                required=True,
            )

        # 7. Confidence threshold
        inputs.float(
            "confidence",
            label="Confidence Threshold",
            default=0.2,
            description="Minimum confidence for a prediction to be included",
        )

        # 8. Delegate execution
        _execution_mode(ctx, inputs)
        inputs.view_target(ctx)
        return types.Property(inputs)

    def _resolve_exemplar(self, ctx):
        """Resolve the exemplar sample from the chosen source."""
        dataset = ctx.dataset
        source = ctx.params.get("exemplar_source", "selected")

        if source == "sample_id":
            sample_id = ctx.params.get("exemplar_sample_id")
            if not sample_id:
                raise ValueError("No exemplar sample ID provided.")
            try:
                return dataset[sample_id.strip()]
            except KeyError:
                raise ValueError(
                    f"Sample ID '{sample_id}' not found in dataset."
                ) from None

        elif source == "saved_view":
            view_name = ctx.params.get("exemplar_saved_view")
            if not view_name:
                raise ValueError("No exemplar saved view selected.")
            view = dataset.load_saved_view(view_name)
            if len(view) == 0:
                raise ValueError(f"Saved view '{view_name}' is empty.")
            if len(view) > 1:
                ctx.ops.notify(
                    f"Saved view '{view_name}' has {len(view)} samples. "
                    "Using the first sample as exemplar."
                )
            return view.first()

        else:  # "selected"
            selected = ctx.selected
            if not selected:
                raise ValueError(
                    "No samples selected. Select a sample in the App "
                    "to use as the visual prompt exemplar."
                )
            if len(selected) > 1:
                ctx.ops.notify(
                    f"{len(selected)} samples selected. "
                    "Using the first as exemplar."
                )
            return dataset[selected[0]]

    def execute(self, ctx):
        exemplar = self._resolve_exemplar(ctx)
        prompt_field = ctx.params.get("prompt_field")

        if not exemplar.has_field(prompt_field):
            raise ValueError(
                f"Field '{prompt_field}' not found on exemplar sample."
            )

        visual_prompts, refer_image, id_to_label = build_visual_prompts(
            exemplar, prompt_field
        )

        pretrained = ctx.params.get("yoloe_model", YOLOE_PRETRAINS[0])
        output_type = ctx.params.get("output_type", "detection")
        label_field = ctx.params.get("label_field", "vp_detections")
        seg_label_field = (
            ctx.params.get("seg_label_field", "vp_instances")
            if output_type == "both"
            else None
        )
        confidence = ctx.params.get("confidence", 0.2)

        # Resolve inference target
        # NOTE: The exemplar sample is intentionally NOT excluded from the
        # target view. It may contain additional instances of the prompted
        # classes beyond the annotated prompts.
        target_source = ctx.params.get("target_source", "current_view")
        if target_source == "saved_view":
            view_name = ctx.params.get("target_saved_view")
            if not view_name:
                raise ValueError("No target saved view selected.")
            target_view = ctx.dataset.load_saved_view(view_name)
        else:
            target_view = ctx.target_view()

        run_yoloe_visual_prompt_detection(
            target_view,
            pretrained,
            visual_prompts,
            refer_image,
            id_to_label,
            label_field,
            output_type=output_type,
            seg_label_field=seg_label_field,
            confidence=confidence,
        )
        ctx.ops.reload_dataset()

    def __call__(
        self,
        sample_collection,
        exemplar_sample_id=None,
        exemplar_saved_view=None,
        prompt_field=None,
        inference_saved_view=None,
        output_type="detection",
        label_field=None,
        seg_label_field=None,
        model_name=None,
        confidence=0.2,
        delegate=False,
    ):
        """Run visual prompt detection via the SDK.

        The "Selected sample" exemplar source is a UI-only concept that
        relies on App selection state. When calling from the SDK, use
        ``exemplar_sample_id`` or ``exemplar_saved_view`` instead.
        Exactly one of the two must be provided.
        """
        if exemplar_sample_id is not None and exemplar_saved_view is not None:
            raise ValueError(
                "Provide either exemplar_sample_id or "
                "exemplar_saved_view, not both."
            )
        if exemplar_sample_id is None and exemplar_saved_view is None:
            raise ValueError(
                "Must provide either exemplar_sample_id or "
                "exemplar_saved_view."
            )
        if prompt_field is None:
            raise ValueError("prompt_field is required.")

        pretrained = model_name or YOLOE_PRETRAINS[0]
        if label_field is None:
            label_field = "vp_detections"
        if seg_label_field is None and output_type == "both":
            seg_label_field = "vp_instances"

        params = dict(
            yoloe_model=pretrained,
            prompt_field=prompt_field,
            output_type=output_type,
            label_field=label_field,
            confidence=confidence,
            delegate=delegate,
            target_source="current_view",
        )

        if exemplar_sample_id is not None:
            params["exemplar_source"] = "sample_id"
            params["exemplar_sample_id"] = exemplar_sample_id
        else:
            params["exemplar_source"] = "saved_view"
            params["exemplar_saved_view"] = exemplar_saved_view

        if inference_saved_view is not None:
            params["target_source"] = "saved_view"
            params["target_saved_view"] = inference_saved_view

        if output_type == "both":
            params["seg_label_field"] = seg_label_field

        ctx = dict(view=sample_collection.view())
        return foo.execute_operator(self.uri, ctx, params=params)

    def list_models(self):
        return list(YOLOE_PRETRAINS)


def register(plugin):
    plugin.register(ZeroShotTasks)
    plugin.register(ZeroShotClassify)
    plugin.register(ZeroShotDetect)
    plugin.register(ZeroShotInstanceSegment)
    plugin.register(ZeroShotSemanticSegment)
    plugin.register(VisualPromptDetect)
