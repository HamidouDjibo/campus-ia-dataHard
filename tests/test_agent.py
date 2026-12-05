from pathlib import Path
from campus_ia.agent import ReActAgent
from campus_ia.tools import TOOLS_JSON_SCHEMA, calcul_moyenne, calendrier_universitaire


def test_tools_json_schema_structure():
    names = {t["function"]["name"] for t in TOOLS_JSON_SCHEMA}
    assert names == {"calcul_moyenne", "calendrier_universitaire"}
    for tool in TOOLS_JSON_SCHEMA:
        assert tool["type"] == "function"
        assert "parameters" in tool["function"]


def test_agent_10_scenarios_without_infinite_loop(tmp_path: Path):
    trace_file = tmp_path / "agent_traces.jsonl"
    agent = ReActAgent(max_iterations=5, trace_log_path=trace_file, use_llm=False)

    scenarios = [
        # 5 scénarios calcul_moyenne
        ("Calcule ma moyenne : Algo : 14/20 (6 crédits), BD : 12/20 (5 crédits), Anglais : 11/20 (3 crédits)", "calcul_moyenne", "ADMIS"),
        ("Suis-je admis par compensation ? Maths : 13/20 (6 crédits), Physique : 8.5/20 (6 crédits)", "calcul_moyenne", "COMPENSATION"),
        ("Quelle est ma décision LMD avec IA : 16/20 (6 crédits), Réseau : 4/20 (4 crédits) ?", "calcul_moyenne", "éliminatoire"),
        ("Calcule ma moyenne et validation : Droit : 8/20 (6 crédits), Économie : 9/20 (6 crédits)", "calcul_moyenne", "AJOURNÉ"),
        ("Validation semestre : Stats : 10/20 (5 crédits), Python : 15/20 (5 crédits), Web : 10/20 (4 crédits)", "calcul_moyenne", "ADMIS"),
        # 5 scénarios calendrier_universitaire
        ("Quelles sont les dates des pré-inscriptions pour les nouveaux bacheliers ?", "calendrier_universitaire", "2026-09-01"),
        ("Quand a lieu la rentrée et le début des cours du semestre 1 ?", "calendrier_universitaire", "2026-10-19"),
        ("Quelles sont les dates des examens du semestre 1 ?", "calendrier_universitaire", "2027-02-08"),
        ("Quand se déroule la session de rattrapage ?", "calendrier_universitaire", "2027-07-26"),
        ("Quelle est la période de dépôt et soutenance des mémoires de Master ?", "calendrier_universitaire", "2027-07-15"),
    ]

    assert len(scenarios) == 10
    for query, expected_tool, expected_substring in scenarios:
        trace = agent.run(query)
        assert trace["stopped_by_limit"] is False
        assert trace["iterations_used"] <= 5
        assert expected_tool in trace["called_tools"]
        assert expected_substring.lower() in trace["final_answer"].lower()

    assert trace_file.exists()
    assert len(trace_file.read_text(encoding="utf-8").strip().splitlines()) == 10


def test_agent_max_iterations_guard(tmp_path: Path):
    """Vérifie qu'un planificateur bloqué sur des actions répétées s'arrête proprement à max_iterations."""
    agent = ReActAgent(max_iterations=2, trace_log_path=tmp_path / "loop.jsonl", use_llm=False)
    agent._fallback_planner = lambda q, h: 'Thought: test boucle\nAction: calendrier_universitaire\nAction Input: {"categorie": "toutes"}'
    trace = agent.run("Test boucle infinie")
    assert trace["stopped_by_limit"] is True
    assert trace["iterations_used"] == 2