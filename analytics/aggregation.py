import glob
import json
import logging
import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from constants import (
    MODEL_ID,
    PRODUCT_REPORTS_PATH,
    UNIVERSAL_PERSONAS_PATH,
    get_bedrock_client,
)
from analytics.pipelines.amazon import DEFAULT_SCHEMA


class ClusterAggregation:
    def __init__(self):
        self.bedrock_client = get_bedrock_client()
        self.product_reports_path = PRODUCT_REPORTS_PATH
        self.universal_personas_path = UNIVERSAL_PERSONAS_PATH

    def generate_universe_personas(self) -> dict:
        """Reads universe personas, appends product-level micro cluster profile interpretations 
        to each key, calls Bedrock, and updates/saves the final payload.
        """

        with open(self.universal_personas_path, "r", encoding="utf-8") as f:
            universe_personas = json.load(f)

        # 2. Read product JSON reports 1 by 1 and populate micro cluster profiles
        pattern = os.path.join(self.product_reports_path, "*.json")
        file_paths = glob.glob(pattern)

        for file_path in file_paths:
            product_filename = os.path.basename(file_path)
            try:
                with open(file_path, "r", encoding="utf-8") as f:
                    report_data = json.load(f)

                cluster_profiles = report_data.get("cluster_profiles", {})
                brand_name = report_data["product"][DEFAULT_SCHEMA["product_name_column"]]

                for cluster_id, profile in cluster_profiles.items():
                    str_key = str(cluster_id)
                    universe_personas[str_key]["brand_distribution"][brand_name]["cluster_name"] = profile.get("cluster_name")
                    universe_personas[str_key]["brand_distribution"][brand_name]["cluster_summary"] = profile.get("cluster_summary", "")

            except Exception as err:
                logging.error(f"Error processing {file_path}: {err}")

        # 3. Call LLM to generate overarching persona name & description
        system_prompt = [{
            "text": (
                "You are an expert Consumer Insights & Brand Analyst.\n"
                "You are provided with global cluster IDs that include product-level micro-cluster interpretations.\n"
                "Synthesize the product-level insights for each cluster_id and output persona attributes.\n\n"
                "Output required for each cluster_id key:\n"
                "- persona_name: Concise, descriptive title for the overarching persona.\n"
                "- description: Strategic summary synthesizing how consumers across products relate to this cluster."
            )
        }]

        tool_config = {
            "tools": [{
                "toolSpec": {
                    "name": "save_persona_analysis",
                    "description": "Returns synthesized persona analysis for each cluster ID.",
                    "inputSchema": {
                        "json": {
                            "type": "object",
                            "properties": {
                                "analysis": {
                                    "type": "object",
                                    "description": "Dictionary where keys are cluster IDs ('0', '1', etc.).",
                                    "additionalProperties": {
                                        "type": "object",
                                        "properties": {
                                            "persona_name": {"type": "string"},
                                            "description": {"type": "string"}
                                        },
                                        "required": ["persona_name", "description"]
                                    }
                                }
                            },
                            "required": ["analysis"]
                        }
                    }
                }
            }],
            "toolChoice": {"tool": {"name": "save_persona_analysis"}}
        }

        try:
            request = {
                "modelId": MODEL_ID,
                "system": system_prompt,
                "messages": [{
                    "role": "user",
                    "content": [{"text": json.dumps({"universe_personas": universe_personas}, ensure_ascii=False)}]
                }],
                "toolConfig": tool_config,
                "inferenceConfig": {"temperature": 0.0, "maxTokens": 4096},
            }

            response = self.bedrock_client.converse(**request)
            content_blocks = response.get("output", {}).get("message", {}).get("content", [])

            llm_analysis = {}
            for block in content_blocks:
                if "toolUse" in block and block["toolUse"].get("name") == "save_persona_analysis":
                    tool_input = block["toolUse"].get("input", {})
                    llm_analysis = tool_input.get("analysis", {})
                    break

            # 4. Attach LLM response to each persona without overwriting product_interpretations
            for key, analysis_data in llm_analysis.items():
                if key in universe_personas:
                    universe_personas[key].update(analysis_data)

            # Save full merged persona JSON to disk
            with open(self.universal_personas_path, "w", encoding="utf-8") as out_file:
                json.dump(universe_personas, out_file, indent=4, ensure_ascii=False)

            logging.info(f"Successfully saved updated universe personas to {self.universal_personas_path}")
            return universe_personas

        except Exception as exc:
            logging.error(f"Error calling LLM or writing universe personas: {exc}")

        return universe_personas

if __name__ == "__main__":
    # Initialize the class
    aggregator = ClusterAggregation()
    
    # Run the generation pipeline
    persona_results = aggregator.generate_universe_personas()
    
    print(f"Successfully generated {len(persona_results)} universe personas.")