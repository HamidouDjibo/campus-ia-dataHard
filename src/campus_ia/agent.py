import json
import os
import re
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from campus_ia.tools import TOOL_REGISTRY, TOOLS_JSON_SCHEMA

DEFAULT_TRACE_LOG = Path("logs/agent_traces.jsonl")
DEFAULT_AGENT_EVAL_OUT = Path("eval/agent_eval.json")

AGENT_10_NATURAL_BENCHMARK: list[dict[str, Any]] = [
    {
        "id": "AG-01",
        "query": "Peux-tu calculer ma moyenne si j'ai obtenu 14/20 en Algorithmique (6 crédits) et 12/20 en Bases de données (4 crédits) ?",
        "expected_tool": "calcul_moyenne",
        "expected_value": 13.2,
    },
    {
        "id": "AG-02",
        "query": "Quelle est ma moyenne pondérée avec 15 en Mathématiques (coeff 5), 11 en Anglais (coeff 3) et 13 en Réseaux (coeff 4) ?",
        "expected_tool": "calcul_moyenne",
        "expected_value": 13.33,
    },
    {
        "id": "AG-03",
        "query": "Calcule ma moyenne semestrielle : UE1 Programmation 9/20 (6 crédits) et UE2 Statistiques 13/20 (6 crédits).",
        "expected_tool": "calcul_moyenne",
        "expected_value": 11.0,
    },
    {
        "id": "AG-04",
        "query": "J'ai 16/20 en Machine Learning (4 crédits) et 10/20 en Droit du numérique (2 crédits). Quelle moyenne ça me fait ?",
        "expected_tool": "calcul_moyenne",
        "expected_value": 14.0,
    },
    {
        "id": "AG-05",
        "query": "Donne-moi ma moyenne avec 8/20 en Analyse (5 crédits) et 12/20 en Algèbre (5 crédits).",
        "expected_tool": "calcul_moyenne",
        "expected_value": 10.0,
    },
    {
        "id": "AG-06",
        "expected_date_substring": "2026-09-01",
        "query": "Quelles sont les dates des inscriptions pour le semestre 1 dans le calendrier ?",
        "expected_tool": "calendrier_universitaire",
        "expected_value": None,
    },
    {
        "id": "AG-07",
        "expected_date_substring": "2026-10-19",
        "query": "Quand commencent les cours du premier semestre selon le calendrier ?",
        "expected_tool": "calendrier_universitaire",
        "expected_value": None,
    },
    {
        "id": "AG-08",
        "expected_date_substring": "2027-02-08",
        "query": "À quelle période sont prévus les examens du semestre 1 ?",
        "expected_tool": "calendrier_universitaire",
        "expected_value": None,
    },
    {
        "id": "AG-09",
        "expected_date_substring": "2027-07-26",
        "query": "Quand a lieu la session de rattrapage dans le calendrier ?",
        "expected_tool": "calendrier_universitaire",
        "expected_value": None,
    },
    {
        "id": "AG-10",
        "expected_date_substring": "2027-07-15",
        "query": "Quelle est la période indicative des soutenances de Master ?",
        "expected_tool": "calendrier_universitaire",
        "expected_value": None,
    },
]


class ReActAgent:
    """
    Agent ReAct piloté par LLM (tool_calls OpenAI / LM Studio ou ReAct textuel).
    Borné par max_iterations pour prévenir toute boucle infinie.
    """

    def __init__(
        self,
        llm_base_url: str | None = None,
        llm_model: str | None = None,
        max_iterations: int = 5,
        trace_log_path: Path = DEFAULT_TRACE_LOG,
        llm_callable: Callable[[list[dict[str, Any]]], Any] | None = None,
    ):
        self.llm_base_url = llm_base_url or os.getenv("CAMPUS_IA_LLM_URL", "http://localhost:1234/v1")
        self.llm_model = llm_model or os.getenv("CAMPUS_IA_LLM_MODEL", "hermes-3-llama-3.2-3b")
        self.max_iterations = max_iterations
        self.trace_log_path = trace_log_path
        self.llm_callable = llm_callable

    def _build_system_prompt(self) -> str:
        return (
            "Tu es l'agent Campus-IA de l'Université Félix Houphouët-Boigny (UFHB).\n"
            "Tu as STRICTEMENT INTERDICTION de calculer une moyenne de tête ou de citer une date de mémoire.\n"
            "Pour toute question sur des notes/crédits, appelle l'outil `calcul_moyenne`.\n"
            "Pour toute question sur des dates/périodes universitaires (inscriptions, cours, congés, examens, "
            "session de rattrapage, soutenances de Master), appelle OBLIGATOIREMENT l'outil `calendrier_universitaire` "
            "(en cas de doute sur la catégorie, utilise `categorie='toutes'` et `semestre='tous'`).\n"
            "Après réception du résultat de l'outil, rédige une réponse claire en français en rappelant "
            "les limites réglementaires ou le caractère d'exemple pédagogique des dates."
        )

    def _call_llm_api(self, messages: list[dict[str, Any]], allow_tools: bool = True) -> dict[str, Any]:
        if self.llm_callable is not None:
            raw = self.llm_callable(messages)
            return raw if isinstance(raw, dict) else {"role": "assistant", "content": str(raw)}

        body: dict[str, Any] = {
            "model": self.llm_model,
            "messages": messages,
            "temperature": 0.0,
            "max_tokens": 260,
        }
        if allow_tools:
            body["tools"] = TOOLS_JSON_SCHEMA
            body["tool_choice"] = "auto"

        req = urllib.request.Request(
            f"{self.llm_base_url.rstrip('/')}/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=180.0) as resp:
            if resp.status != 200:
                raise RuntimeError(f"Erreur HTTP serveur LLM : {resp.status}")
            data = json.loads(resp.read().decode("utf-8"))
            return data["choices"][0]["message"]

    @staticmethod
    def _parse_text_react(text: str) -> dict[str, Any] | None:
        action_m = re.search(r"Action:\s*([a-zA-Z0-9_]+)", text)
        input_m = re.search(r"Action Input:\s*(\{.*\})", text, flags=re.DOTALL)
        if not action_m:
            return None
        action_name = action_m.group(1).strip()
        raw_json = input_m.group(1).strip() if input_m else "{}"
        try:
            return {"action": action_name, "action_input": json.loads(raw_json)}
        except json.JSONDecodeError as exc:
            return {"action": action_name, "error": str(exc)}

    def run(self, query: str) -> dict[str, Any]:
        t0 = time.perf_counter()
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": self._build_system_prompt()},
            {"role": "user", "content": query},
        ]
        steps_log: list[dict[str, Any]] = []
        called_tools: list[str] = []
        final_answer = ""
        stopped_by_limit = False

        for iteration in range(1, self.max_iterations + 1):
            try:
                msg = self._call_llm_api(messages, allow_tools=True)
            except Exception as exc:
                final_answer = f"Serveur LLM indisponible pour l'agent ReAct ({exc})."
                steps_log.append({"iteration": iteration, "error": str(exc)})
                break

            tool_calls = msg.get("tool_calls") or []
            content = (msg.get("content") or "").strip()

            # Cas 1 : Appel d'outil natif OpenAI / LM Studio (tool_calls)
            if tool_calls:
                messages.append({"role": "assistant", "content": content, "tool_calls": tool_calls})
                for tc in tool_calls:
                    fn = tc.get("function", {})
                    action_name = fn.get("name", "")
                    raw_args = fn.get("arguments", "{}")
                    try:
                        action_input = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                        if action_name not in TOOL_REGISTRY:
                            observation = {"erreur": f"Outil inconnu '{action_name}'."}
                        else:
                            observation = TOOL_REGISTRY[action_name](**action_input)
                            called_tools.append(action_name)
                    except Exception as exc:
                        action_input = {"raw": raw_args}
                        observation = {"erreur": f"Échec exécution {action_name} : {exc}"}

                    steps_log.append({
                        "iteration": iteration,
                        "thought": content or f"Appel structuré de {action_name}",
                        "action": action_name,
                        "action_input": action_input,
                        "observation": observation,
                    })
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tc.get("id", f"call_{iteration}"),
                        "content": json.dumps(observation, ensure_ascii=False),
                    })
                continue

            # Cas 2 : ReAct textuel (pour compatibilité tests ou modèles sans tool_calls)
            parsed_text = self._parse_text_react(content)
            if parsed_text is not None:
                action_name = parsed_text["action"]
                if "error" in parsed_text:
                    observation = {"erreur": f"JSON invalide : {parsed_text['error']}"}
                    action_input = {}
                elif action_name not in TOOL_REGISTRY:
                    observation = {"erreur": f"Outil inconnu '{action_name}'."}
                    action_input = parsed_text.get("action_input", {})
                else:
                    action_input = parsed_text.get("action_input", {})
                    try:
                        observation = TOOL_REGISTRY[action_name](**action_input)
                        called_tools.append(action_name)
                    except Exception as exc:
                        observation = {"erreur": f"Échec exécution {action_name} : {exc}"}

                steps_log.append({
                    "iteration": iteration,
                    "thought": content,
                    "action": action_name,
                    "action_input": action_input,
                    "observation": observation,
                })
                messages.append({"role": "assistant", "content": content})
                messages.append({"role": "user", "content": f"Observation: {json.dumps(observation, ensure_ascii=False)}"})
                continue

            # Cas 3 : Réponse finale
            final_answer = re.sub(r"^.*?Final Answer:\s*", "", content, flags=re.DOTALL).strip()
            steps_log.append({"iteration": iteration, "final_answer": final_answer})
            break
        else:
            stopped_by_limit = True
            final_answer = "Arrêt de sécurité : nombre maximal d'itérations atteint sans réponse finale."

        latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        trace_record = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "llm_model": self.llm_model,
            "query": query,
            "max_iterations": self.max_iterations,
            "iterations_used": len(steps_log),
            "stopped_by_limit": stopped_by_limit,
            "called_tools": called_tools,
            "steps": steps_log,
            "final_answer": final_answer,
            "latency_ms": latency_ms,
        }

        self.trace_log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.trace_log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(trace_record, ensure_ascii=False) + "\n")

        return trace_record


def evaluate_agent_on_10_queries(
    agent: ReActAgent | None = None,
    out_path: Path = DEFAULT_AGENT_EVAL_OUT,
) -> dict[str, Any]:
    """Évalue l'agent avec un vrai LLM sur 10 phrases en langage naturel et enregistre le taux de réussite."""
    ag = agent or ReActAgent()
    results = []
    success_count = 0

    for case in AGENT_10_NATURAL_BENCHMARK:
        trace = ag.run(case["query"])
        no_step_error = not any("error" in st for st in trace["steps"])
        tool_ok = (case["expected_tool"] in trace["called_tools"]) and (not trace["stopped_by_limit"]) and no_step_error
        args_ok = False
        value_ok = True

        for st in trace["steps"]:
            if st.get("action") == case["expected_tool"] and isinstance(st.get("observation"), dict):
                obs = st["observation"]
                if "erreur" not in obs:
                    args_ok = True
                    if case.get("expected_value") is not None:
                        value_ok = abs(float(obs.get("moyenne_ponderee", -1)) - float(case["expected_value"])) <= 0.05
                    if case.get("expected_date_substring"):
                        events_str = json.dumps(obs.get("evenements", []), ensure_ascii=False)
                        value_ok = case["expected_date_substring"] in events_str

        passed = tool_ok and args_ok and value_ok
        if passed:
            success_count += 1

        results.append({
            "id": case["id"],
            "query": case["query"],
            "expected_tool": case["expected_tool"],
            "called_tools": trace["called_tools"],
            "iterations_used": trace["iterations_used"],
            "stopped_by_limit": trace["stopped_by_limit"],
            "passed": passed,
            "final_answer": trace["final_answer"],
        })

    summary = {
        "llm_model": ag.llm_model,
        "total_scenarios": len(results),
        "passed_count": success_count,
        "success_rate_str": f"{success_count}/{len(results)}",
        "success_rate": round(success_count / len(results), 4),
        "details": results,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary
