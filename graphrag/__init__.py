"""F1 Graph-RAG assistant (Milestone 3).

Pipeline: input preprocessing (intent + entities + session cache)
-> graph retrieval (parameterised Cypher templates on the Milestone 2 graph)
-> LLM layer (grounded answer from the retrieved rows only)
-> Streamlit interface.  A separate path scores the Milestone 1 podium model
and explains the prediction from live SHAP values and pre-race graph facts.
"""

__version__ = "3.0.0"
