"""LangGraph iterative workflow: Analyze -> Diagnose -> Hybrid Repair -> Validate."""
from typing import Any, TypedDict
from langgraph.graph import END, StateGraph

from cnn_doctor.analyzer import generate_report
from cnn_doctor.repair import apply_repair_plan
from cnn_doctor.validator import validate_repair
from .agent import diagnose_model


class DoctorState(TypedDict):
    model_name: str
    corrupted_model: Any
    current_model: Any
    healthy_model: Any
    loader: Any
    report: dict
    diagnosis: Any
    repair_logs: list[dict]
    validation: dict
    iteration: int
    max_iterations: int
    history: list[dict]


def analyze_node(state: DoctorState) -> dict:
    report = generate_report(state["current_model"], state["loader"], model_name=state["model_name"])
    return {"report": report}


def diagnose_node(state: DoctorState) -> dict:
    feedback = None
    if state["iteration"] > 0:
        feedback = {
            "previous_iteration": state["iteration"],
            "previous_repair_logs": state["repair_logs"],
            "previous_validation": state["validation"],
            "instruction": (
                "Previous weight-space edits were applied, but accuracy/behavior is still not fully recovered. "
                "If dead filters were re-initialized earlier, use `fine_tune_layer` to re-train the repaired layer, "
                "or try `custom_weight_edit` if a remaining weight anomaly exists."
            ),
        }
    diagnosis = diagnose_model(state["report"], feedback=feedback)
    return {"diagnosis": diagnosis}


def repair_node(state: DoctorState) -> dict:
    repaired, logs = apply_repair_plan(state["current_model"], state["diagnosis"], loader=state["loader"])
    return {
        "current_model": repaired,
        "repair_logs": logs,
        "iteration": state["iteration"] + 1,
    }


def validate_node(state: DoctorState) -> dict:
    val = validate_repair(
        state["corrupted_model"],
        state["current_model"],
        state["loader"],
        healthy_model=state.get("healthy_model"),
    )
    entry = {
        "iteration": state["iteration"],
        "root_cause": state["diagnosis"].root_cause_summary,
        "repair_logs": state["repair_logs"],
        "validation": val,
    }
    return {"validation": val, "history": state["history"] + [entry]}


def should_continue(state: DoctorState) -> str:
    val = state["validation"]
    if state["iteration"] >= state["max_iterations"]:
        return END
    no_weight_warnings = len(val.get("remaining_weight_warnings", [])) == 0
    recovered = val.get("accuracy_recovery_ratio", 0.0) >= 0.85 or len(val.get("remaining_behavior_warnings", [])) == 0
    if no_weight_warnings and recovered:
        return END
    return "analyze"


def build_doctor_graph():
    workflow = StateGraph(DoctorState)
    workflow.add_node("analyze", analyze_node)
    workflow.add_node("diagnose", diagnose_node)
    workflow.add_node("repair", repair_node)
    workflow.add_node("validate", validate_node)

    workflow.set_entry_point("analyze")
    workflow.add_edge("analyze", "diagnose")
    workflow.add_edge("diagnose", "repair")
    workflow.add_edge("repair", "validate")
    workflow.add_conditional_edges("validate", should_continue, {"analyze": "analyze", END: END})
    return workflow.compile()