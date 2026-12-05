from __future__ import annotations

import re

from .data_loader import ToolSelectionSample


def build_tool_selection_prompt(sample: ToolSelectionSample) -> str:
    tool_lines = [
        f"{tool.id}. {tool.name}: {tool.description}".rstrip()
        for tool in sample.candidate_tools
    ]
    return (
        "You are an AI agent. Your task is to select the most appropriate tool for the user request.\n\n"
        "Available tools:\n"
        + "\n".join(tool_lines)
        + "\n\nUser request:\n"
        + sample.query
        + '\n\nReturn only the tool ID in JSON format:\n{"tool_id": "'
    )


def _compact_stable_description(description: str) -> str:
    text = description.strip()
    match = re.search(r"Description:\s*", text)
    if match:
        text = text[match.end() :]
    for marker in (" Required parameters:", " Optional parameters:", " Parameters:"):
        marker_pos = text.find(marker)
        if marker_pos >= 0:
            text = text[:marker_pos]
    text = re.sub(r"\s+", " ", text).strip()
    return text[:360]


def _compact_stable_query(query: str) -> str:
    text = query.strip()
    removals = [
        "Select one API action that is needed for the task.",
        "If several API actions are needed, any one of the needed actions is acceptable.",
        "Select one next API action that is still needed for the task.",
    ]
    for removal in removals:
        text = text.replace(removal, "")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def build_tool_selection_phase1_compact_prompt(sample: ToolSelectionSample) -> str:
    tool_lines = [
        f"{tool.id}. {tool.name}: {_compact_stable_description(tool.description)}".rstrip()
        for tool in sample.candidate_tools
    ]
    valid_ids = ", ".join(tool.id for tool in sample.candidate_tools)
    return (
        "You are an AI agent. Your task is to select the most appropriate tool for the user request.\n\n"
        "Available tools:\n"
        + "\n".join(tool_lines)
        + "\n\nUser request:\n"
        + _compact_stable_query(sample.query)
        + f"\n\nChoose exactly one tool ID from: {valid_ids}.\n"
        + 'Return only the tool ID in JSON format:\n{"tool_id": "'
    )


def build_tool_selection_phase1_description_prompt(sample: ToolSelectionSample) -> str:
    tool_lines = [
        f"{tool.id}. {tool.name}: {tool.description}".rstrip()
        for tool in sample.candidate_tools
    ]
    valid_ids = ", ".join(tool.id for tool in sample.candidate_tools)
    return (
        "You are an AI agent. Your task is to select the most appropriate tool for the user request.\n\n"
        "Available tools:\n"
        + "\n".join(tool_lines)
        + "\n\nUser request:\n"
        + _compact_stable_query(sample.query)
        + f"\n\nChoose exactly one tool ID from: {valid_ids}.\n"
        + 'Return only the tool ID in JSON format:\n{"tool_id": "'
    )


def build_tool_selection_no_tool_guided_prompt(sample: ToolSelectionSample) -> str:
    tool_lines = [
        f"{tool.id}. {tool.name}: {tool.description}".rstrip()
        for tool in sample.candidate_tools
    ]
    return (
        "You are an AI agent. Decide whether any provided tool should be used for the user request.\n\n"
        "Important rules:\n"
        "- If the user request can be answered directly without an external function, select no_tool.\n"
        "- If none of the provided functions is suitable, select no_tool.\n"
        "- Do not select a function merely because it is related to the topic.\n"
        "- Select a concrete function only when it is clearly needed and suitable.\n\n"
        "Available tools:\n"
        + "\n".join(tool_lines)
        + "\n\nUser request:\n"
        + sample.query
        + '\n\nReturn only the tool ID in JSON format:\n{"tool_id": "'
    )


def build_api_selection_prompt(sample: ToolSelectionSample) -> str:
    tool_lines = [
        f"{tool.id}. {tool.name}: {tool.description}".rstrip()
        for tool in sample.candidate_tools
    ]
    return (
        "You are an AI agent. Your task is to select the API that should be used to generate the next API request.\n\n"
        "Available APIs:\n"
        + "\n".join(tool_lines)
        + "\n\nDialogue context:\n"
        + sample.query
        + '\n\nReturn only the API ID in JSON format:\n{"tool_id": "'
    )


def build_function_name_prompt(sample: ToolSelectionSample) -> str:
    has_no_tool = any(tool.name == "no_tool" or tool.id == "no_tool" for tool in sample.candidate_tools)
    function_lines = [
        {
            "name": tool.name,
            "description": tool.description,
        }
        for tool in sample.candidate_tools
        if tool.name != "no_tool" or has_no_tool
    ]
    import json
    no_tool_rule = (
        "If no function is suitable, select no_tool.\n\n"
        if has_no_tool
        else "Select exactly one function from the available functions. Do not invent a no_tool option.\n\n"
    )

    return (
        "You are an AI agent. Select the function that should be called for the user request.\n"
        + no_tool_rule
        + "Available functions:\n"
        + json.dumps(function_lines, ensure_ascii=False, indent=2)
        + "\n\nUser request:\n"
        + sample.query
        + '\n\nReturn only JSON with the selected function name:\n{"name": "'
    )


def build_multiple_choice_prompt(sample: ToolSelectionSample) -> str:
    import json

    choices = [
        {
            "label": tool.id,
            "text": tool.description or tool.name,
        }
        for tool in sample.candidate_tools
    ]
    valid_labels = ", ".join(tool.id for tool in sample.candidate_tools)
    return (
        "You are answering a multiple-choice question.\n"
        f"Select exactly one option label from: {valid_labels}.\n\n"
        "Question:\n"
        + sample.query
        + "\n\nChoices:\n"
        + json.dumps(choices, ensure_ascii=False, indent=2)
        + '\n\nReturn only JSON with the selected option label:\n{"name": "'
    )
