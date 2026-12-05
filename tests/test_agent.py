import json
from pathlib import Path
from campus_ia.agent import AGENT_10_NATURAL_BENCHMARK, ReActAgent
from campus_ia.tools import TOOLS_JSON_SCHEMA, calcul_moyenne, calendrier_universitaire


def test_tools_json_schema_and_disclaimers():
    names = {t["function"]["name"] for t in TOOLS_JSON_SCHEMA}
    assert names == {"calcul_moyenne", "calendrier_universitaire"}

    cal = calendrier_universitaire(categorie="examens")
    assert cal["statut_donnees"] == "EXEMPLE_PEDAGOGIQUE_NON_OFFICIEL"
    assert "exemple" in cal["avertissement"].lower()

    moy = calcul_moyenne([{"ue": "UE1", "note": 14, "credits": 6}, {"ue": "UE2", "note": 11, "credits": 4}])
    assert moy["moyenne_ponderee"] == 12.8
    assert "règlement pédagogique" in moy["note_reglementaire"]


def test_react_agent_loop_and_max_iterations_guard(tmp_path: Path):
    assert len(AGENT_10_NATURAL_BENCHMARK) == 10

    def mock_llm(messages):
        if len(messages) == 2:
            return 'Thought: Consultation calendrier.\nAction: calendrier_universitaire\nAction Input: {"categorie": "examens"}'
        return "Thought: Dates reçues.\nFinal Answer: Voici les dates indicatives d'examens."

    agent = ReActAgent(max_iterations=5, trace_log_path=tmp_path / "traces.jsonl", llm_callable=mock_llm)
    trace = agent.run("Quand ont lieu les examens ?")
    assert trace["stopped_by_limit"] is False
    assert trace["iterations_used"] == 2
    assert trace["called_tools"] == ["calendrier_universitaire"]

    loop_agent = ReActAgent(
        max_iterations=2,
        trace_log_path=tmp_path / "loop.jsonl",
        llm_callable=lambda msgs: 'Thought: boucle\nAction: calendrier_universitaire\nAction Input: {"categorie": "toutes"}',
    )
    loop_trace = loop_agent.run("Test boucle")
    assert loop_trace["stopped_by_limit"] is True
    assert loop_trace["iterations_used"] == 2
