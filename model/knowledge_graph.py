import networkx as nx
import matplotlib.pyplot as plt

# 1. Your existing mapping (The Source of Truth)
KNOWLEDGE_GRAPH_DATA = {
    "CADC0872": {"name": "Magnetometer_X", "subsystem": "ADCS", "unit": "Tesla", "desc": "Magnetic field strength on X-axis"},
    "CADC0873": {"name": "Magnetometer_Y", "subsystem": "ADCS", "unit": "Tesla", "desc": "Magnetic field strength on Y-axis"},
    "CADC0874": {"name": "Magnetometer_Z", "subsystem": "ADCS", "unit": "Tesla", "desc": "Magnetic field strength on Z-axis"},
    "CADC0884": {"name": "Sun_Sensor_PD1", "subsystem": "ADCS", "unit": "Degree", "desc": "Coarse Sun Sensor Photodiode 1"},
    "CADC0886": {"name": "Sun_Sensor_PD2", "subsystem": "ADCS", "unit": "Degree", "desc": "Coarse Sun Sensor Photodiode 2"},
    "CADC0888": {"name": "Sun_Sensor_PD3", "subsystem": "ADCS", "unit": "Degree", "desc": "Coarse Sun Sensor Photodiode 3"},
    "CADC0890": {"name": "Sun_Sensor_PD4", "subsystem": "ADCS", "unit": "Degree", "desc": "Coarse Sun Sensor Photodiode 4"},
    "CADC0892": {"name": "Sun_Sensor_PD5", "subsystem": "ADCS", "unit": "Degree", "desc": "Coarse Sun Sensor Photodiode 5"},
    "CADC0894": {"name": "Sun_Sensor_PD6", "subsystem": "ADCS", "unit": "Degree", "desc": "Coarse Sun Sensor Photodiode 6"}
}

# 2. Initialize the Directed Graph
G = nx.DiGraph()

# 3. Build the Graph structure
for cid, info in KNOWLEDGE_GRAPH_DATA.items():
    sub = info["subsystem"]
    
    # Add Subsystem Node (if it doesn't exist)
    if not G.has_node(sub):
        G.add_node(sub, type="Subsystem", color="red")
    
    # Add Sensor Node with all metadata
    G.add_node(cid, 
               name=info["name"], 
               unit=info["unit"], 
               desc=info["desc"], 
               type="Sensor", 
               color="skyblue")
    
    # Create the Relationship (Edge)
    # Logic: The Sensor "belongs to" the Subsystem
    G.add_edge(cid, sub, label="BELONGS_TO")

print(f"Knowledge Graph Built: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges.")

# 4. Professional Diagnostic Query Function
def get_anomaly_context(channel_id):
    """
    This is the function that makes the Knowledge Graph powerful.
    It retrieves not just the sensor info, but its relationship to the satellite.
    """
    if channel_id not in G:
        return "Unknown Sensor ID"

    # Get primary info
    sensor_info = G.nodes[channel_id]
    
    # Find the subsystem (the node this sensor points to)
    subsystem = list(G.successors(channel_id))[0]
    
    # Find all 'Sibling' sensors (other sensors in the same subsystem)
    # This is crucial for the LLM to understand redundancy
    siblings = [n for n in G.predecessors(subsystem) if n != channel_id]
    sibling_names = [G.nodes[s]['name'] for s in siblings]

    # Construct the Context Object for the LLM
    context = {
        "sensor_name": sensor_info['name'],
        "description": sensor_info['desc'],
        "unit": sensor_info['unit'],
        "subsystem": subsystem,
        "redundant_sensors": sibling_names,
        "impact_statement": f"Anomalies in {sensor_info['name']} may degrade the {subsystem} control loops."
    }
    
    return context