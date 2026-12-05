import json
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import urllib.request

from campus_ia.tools import TOOL_REGISTRY, TOOLS_JSON_SCHEMA

DEFAULT_TRACE_LOG = Path("logs/agent_traces.jsonl")


class ReActAgent:
    """
    Agent ReAct borné avec journalisation complète (Thought -> Action -> Observation -> Final Answer).
    Compatible avec un serveur LLM local OpenAI-compatible (Ollama / LM Studio) ou un routeur déterministe.
    """

    def __init__(
        self,
        llm_base_url: str | None = None,
        llm_model: str | None = None,
        max_iterations: int = 5,
        trace_log_path: Path = DEFAULT_TRACE_LOG,
        use_llm: bool = True,
    ):
        self.llm_base_url = llm_base_url or os.getenv("CAMPUS_IA_LLM_URL", "http://localhost:11434/v1")
        self.llm_model = llm_model or os.getenv("CAMPUS_IA_LLM_MODEL", "qwen2.5:3b")
        self.max_iterations = max_iterations
        self.trace_log_path = trace_log_path
        self.use_llm = use_llm

    def _build_system_prompt(self) -> str:
        tools_desc = json.dumps(TOOLS_JSON_SCHEMA, ensure_ascii=False, indent=2)
        return (
            "Tu es l'agent Campus-IA de l'Université Félix Houphouët-Boigny (UFHB). "
            "Tu résous les demandes des étudiants en suivant strictement le format ReAct :\n"
            "Thought: <raisonnement concis sur l'action nécessaire>\n"
            "Action: <nom exact de l'outil parmi calcul_moyenne, calendrier_universitaire ou NONE>\n"
            "Action Input: <objet JSON valide conforme au schéma de l'outil>\n\n"
            "Dès que tu disposes de l'Observation suffisante, réponds uniquement avec :\n"
            "Thought: <synthèse du résultat obtenu>\n"
            "Final Answer: <réponse claire et institutionnelle en français>\n\n"
            f"Outils disponibles (JSON Schema) :\n{tools_desc}"
        )

    def _call_local_llm(self, messages: list[dict[str, str]]) -> str | None:
        if not self.use_llm:
            return None
        try:
            payload = json.dumps({
                "model": self.llm_model,
                "messages": messages,
                "temperature": 0.0,
                "max_tokens": 400,
            }).encode("utf-8")
            req = urllib.request.Request(
                f"{self.llm_base_url.rstrip('/')}/chat/completions",
                data=payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=20.0) as resp:
                if resp.status == 200:
                    data = json.loads(resp.read().decode("utf-8"))
                    return data["choices"][0]["message"]["content"].strip()
        except Exception:
            return None
        return None

    def _fallback_planner(self, query: str, history: list[dict[str, Any]]) -> str:
        """Planificateur déterministe de secours si le serveur LLM local n'est pas joignable."""
        if history:
            last_obs = history[-1]["observation"]
            if "moyenne_ponderee" in last_obs:
                return (
                    "Thought: Le calcul de moyenne pondérée est terminé, je peux formuler la décision LMD.\n"
                    f"Final Answer: Votre moyenne générale pondérée est de {last_obs['moyenne_ponderee']}/20 "
                    f"({last_obs['credits_valides_directement']}/{last_obs['total_credits']} crédits validés directement). "
                    f"Décision : {last_obs['decision']}."
                )
            if "evenements" in last_obs:
                evs = last_obs["evenements"]
                if not evs:
                    return (
                        "Thought: Aucun événement ne correspond exactement aux filtres demandés.\n"
                        "Final Answer: Aucune date correspondante n'a été trouvée dans le calendrier universitaire UFHB."
                    )
                lines = [f"- {e['evenement']} : du {e['date_debut']} au {e['date_fin']} ({e['semestre']})" for e in evs[:4]]
                return (
                    "Thought: Les dates officielles ont été extraites du calendrier universitaire.\n"
                    "Final Answer: Voici les dates clés du calendrier universitaire UFHB :\n" + "\n".join(lines)
                )

        q_low = query.lower()
        # Détection d'une demande de calcul de moyenne avec notes/crédits dans le texte
        pairs = re.findall(
            r"([A-Za-zÀ-ÿ0-9_\-\s]{2,25}?)\s*[:=\(]\s*(\d+(?:[.,]\d+)?)\s*(?:/20)?\s*(?:,|;|avec|\()\s*(\d+(?:[.,]\d+)?)\s*cr[eé]dit",
            query,
            flags=re.IGNORECASE,
        )
        if any(k in q_low for k in ("moyenne", "validation", "crédit", "credit", "compens", "admis")) and pairs:
            notes_ue = [
                {
                    "ue": ue.strip(" -,"),
                    "note": float(note.replace(",", ".")),
                    "credits": float(cred.replace(",", ".")),
                }
                for ue, note, cred in pairs
            ]
            payload = json.dumps({"notes_ue": notes_ue}, ensure_ascii=False)
            return (
                "Thought: L'étudiant demande le calcul de sa moyenne pondérée par les crédits LMD.\n"
                "Action: calcul_moyenne\n"
                f"Action Input: {payload}"
            )

        # Détection d'une demande sur le calendrier universitaire
        if any(k in q_low for k in ("date", "quand", "calendrier", "rentrée", "rentree", "rattrapage", "examen", "soutenance", "inscription", "congé", "conge")):
            cat = "toutes"
            for candidate, kws in [
                ("soutenance", ("soutenance", "mémoire", "memoire")),
                ("inscription", ("inscription", "pré-inscription", "bachelier")),
                ("conges", ("congé", "conge", "vacance")),
                ("examens", ("examen", "rattrapage", "session", "résultat")),
                ("cours", ("rentrée", "rentree", "début des cours")),
            ]:
                if any(w in q_low for w in kws):
                    cat = candidate
                    break
            sem = "S1" if "semestre 1" in q_low or " s1" in q_low else ("S2" if "semestre 2" in q_low or " s2" in q_low else "tous")
            kw = "rattrapage" if "rattrapage" in q_low else ""
            payload = json.dumps({"categorie": cat, "semestre": sem, "mot_cle": kw}, ensure_ascii=False)
            return (
                "Thought: L'étudiant interroge les dates officielles du calendrier universitaire de l'UFHB.\n"
                "Action: calendrier_universitaire\n"
                f"Action Input: {payload}"
            )

        return (
            "Thought: Cette demande ne nécessite pas d'appel d'outil de calcul ou de calendrier.\n"
            "Final Answer: Je peux vous aider à calculer votre moyenne pondérée LMD ou à consulter les dates du calendrier universitaire UFHB."
        )

    @staticmethod
    def _parse_react_step(text: str) -> dict[str, Any]:
        thought_m = re.search(r"Thought:\s*(.+?)(?=\n(?:Action|Final Answer):|$)", text, flags=re.DOTALL)
        final_m = re.search(r"Final Answer:\s*(.+)$", text, flags=re.DOTALL)
        thought = thought_m.group(1).strip() if thought_m else ""

        if final_m:
            return {"type": "final", "thought": thought, "final_answer": final_m.group(1).strip()}

        action_m = re.search(r"Action:\s*([a-zA-Z0-9_]+)", text)
        input_m = re.search(r"Action Input:\s*(\{.*\})", text, flags=re.DOTALL)
        if action_m:
            action_name = action_m.group(1).strip()
            raw_json = input_m.group(1).strip() if input_m else "{}"
            try:
                action_input = json.loads(raw_json)
            except json.JSONDecodeError:
                action_input = {}
            return {"type": "action", "thought": thought, "action": action_name, "action_input": action_input}

        return {"type": "final", "thought": thought, "final_answer": text.strip()}

    def run(self, query: str) -> dict[str, Any]:
        """Exécute la boucle ReAct bornée par max_iterations et journalise chaque étape."""
        t0 = time.perf_counter()
        messages = [
            {"role": "system", "content": self._build_system_prompt()},
            {"role": "user", "content": query},
        ]
        steps_log: list[dict[str, Any]] = []
        called_tools: list[str] = []
        final_answer = ""
        stopped_by_limit = False

        for iteration in range(1, self.max_iterations + 1):
            raw_step = self._call_local_llm(messages)
            planner_mode = "llm"
            if not raw_step:
                raw_step = self._fallback_planner(query, steps_log)
                planner_mode = "deterministic_fallback"

            parsed = self._parse_react_step(raw_step)
            if parsed["type"] == "final":
                final_answer = parsed["final_answer"]
                steps_log.append(
                    {
                        "iteration": iteration,
                        "planner": planner_mode,
                        "thought": parsed["thought"],
                        "final_answer": final_answer,
                    }
                )
                break

            action_name = parsed["action"]
            action_input = parsed["action_input"]

            if action_name not in TOOL_REGISTRY:
                observation = {"erreur": f"Outil inconnu '{action_name}'. Outils valides : {list(TOOL_REGISTRY.keys())}"}
            else:
                try:
                    observation = TOOL_REGISTRY[action_name](**action_input)
                    called_tools.append(action_name)
                except Exception as exc:
                    observation = {"erreur": f"Échec exécution outil {action_name} : {exc}"}

            steps_log.append(
                {
                    "iteration": iteration,
                    "planner": planner_mode,
                    "thought": parsed["thought"],
                    "action": action_name,
                    "action_input": action_input,
                    "observation": observation,
                }
            )
            messages.append({"role": "assistant", "content": raw_step})
            messages.append({"role": "user", "content": f"Observation: {json.dumps(observation, ensure_ascii=False)}"})
        else:
            stopped_by_limit = True
            final_answer = (
                "Limite maximale d'itérations atteinte sans convergence. "
                "Veuillez reformuler votre demande avec des paramètres précis."
            )

        latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        trace_record = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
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