import networkx as nx
import pandas as pd
import matplotlib.pyplot as plt

class TemporalKnowledgeGraph:
    def __init__(self):
        """
        Initialize an empty TKG using a directed graph
        """
        self.graph = nx.DiGraph()
        self.edges = []  # To store (head, relation, tail, timestamp)

    def add_fact(self, head, relation, tail, timestamp):
        """
        Add a fact (h, r, t, t) to the graph with timestamp
        """
        if not isinstance(timestamp, (int, float)): #Add assertion for datatype of timestamp
            raise TypeError("Timestamp must be a number (int or float)")

        self.graph.add_node(head)
        self.graph.add_node(tail)
        self.graph.add_edge(head, tail, relation=relation, timestamp=timestamp)
        self.edges.append((head, relation, tail, timestamp))

    def query_facts_at_time(self, timestamp):
        """
        Retrieve all facts that were valid at a specific timestamp
        """
        return [(h, r, t) for h, r, t, t_edge in self.edges if t_edge == timestamp]  # Corrected variable name

    def get_entity_history(self, entity):
        """
        Retrieve the full history of an entity's relations over time
        """
        return [(h, r, t, t_edge) for h, r, t, t_edge in self.edges if h == entity or t == entity] #Corrected variable name

    def display_graph(self):
        """
        Print the TKG as a structured DataFrame
        """
        df = pd.DataFrame(self.edges, columns=["Head", "Relation", "Tail", "Timestamp"])
        print(df)

    # @staticmethod #changed to static method
    def visualize_graph(self): #pass in graph as argument
        """
        Draws the Temporal Knowledge Graph
        """
        plt.figure(figsize=(16, 10))
        pos = nx.spring_layout(self.graph)
        edge_labels = {(h, t): self.graph[h][t]['relation'] for h, t in self.graph.edges()}
        nx.draw(self.graph, pos, with_labels=True, node_color='lightblue', edge_color='gray', node_size=2000, font_size=10)
        nx.draw_networkx_edge_labels(self.graph, pos, edge_labels=edge_labels, font_size=9)
        plt.title('Temporal Knowledge Graph')
        plt.show()


class DynamicTemporalKnowledgeGraph(TemporalKnowledgeGraph):
    def update_relation(self, head, old_relation, tail, new_relation, timestamp):
        """
        Modify an existing relation between two entities
        """
        found = False # Add a flag to indicate if the relation was found
        for i, (h, r, ta, ti) in enumerate(self.edges):
            if h == head and r == old_relation and ta == tail:
                self.edges[i] = (head, new_relation, tail, timestamp)
                if self.graph.has_edge(head, tail): #Check that the edge exist
                    self.graph[head][tail]['relation'] = new_relation
                    self.graph[head][tail]['timestamp'] = timestamp
                print(f"Updates relation: ({head}, {old_relation} -> {new_relation}, {tail} at {timestamp})")
                found = True # Set the flag to True
                break # Exit the loop after updating the relation
        if not found: # If the relation was not found, print a message
            print(f"No existing relation found to update: ({head}, {old_relation}, {tail})")

    def remove_fact(self, head, relation, tail):
        """
        Remove a fact from the graph
        """
        original_length = len(self.edges)
        self.edges = [(h, r, ta, ti) for (h, r, ta, ti) in self.edges if not (h == head and r == relation and ta == tail)]
        if len(self.edges) < original_length:
            if self.graph.has_edge(head, tail):
                self.graph.remove_edge(head, tail)
            print(f"Removed fact: ({head}, {relation}, {tail})")
        else:
            print(f"Fact not found: ({head}, {relation}, {tail})")

    def remove_entity(self, entity):
        """
        Remove an entity and all its relations
        """
        original_length = len(self.edges)
        self.edges = [(h, r, ta, ti) for (h, r, ta, ti) in self.edges if h != entity and ta != entity]
        removed_from_edges = original_length - len(self.edges)

        nodes_removed = 0
        if self.graph.has_node(entity):
            self.graph.remove_node(entity)
            nodes_removed = 1

        print(f"Removed entity: {entity}. Removed from Edges: {removed_from_edges}. Removed nodes: {nodes_removed}")

    def add_sensor_reading(self, sensor_id, reading_type, value, timestamp, uncertainty=None):
        """Adds a sensor reading as a node with its properties."""
        node_id = f"{sensor_id}_{reading_type}_{timestamp}"  # Unique ID
        self.graph.add_node(node_id, type="sensor_reading", sensor_id=sensor_id,
                            reading_type=reading_type, value=value, timestamp=timestamp,
                            uncertainty=uncertainty if uncertainty is not None else 0.0)  # Include uncertainty

        self.edges.append((node_id, "has_value", value, timestamp)) #Store value in edge
        return node_id

    def link_sensor_readings(self, node1_id, node2_id, relation, timestamp, confidence=1.0):
         """Links two sensor readings with a specified relation."""
         self.graph.add_edge(node1_id, node2_id, relation=relation, timestamp=timestamp, confidence=confidence)
         self.edges.append((node1_id, relation, node2_id, timestamp))

    def add_fused_data(self, fusion_algorithm, data_type, value, timestamp, inputs=None, confidence=1.0):
        """Adds the output of a sensor fusion algorithm as a node."""
        node_id = f"fusion_{fusion_algorithm}_{data_type}_{timestamp}"
        self.graph.add_node(node_id, type="fused_data", fusion_algorithm=fusion_algorithm,
                            data_type=data_type, value=value, timestamp=timestamp, confidence=confidence)

        if inputs: #Inputs is a list of sensor node ids
            for input_node_id in inputs:
                self.link_sensor_readings(node_id, input_node_id, "derived_from", timestamp, confidence)
        return node_id
    
    def detect_anomaly(self, node_id, threshold):
        """Detects anomalies based on a simple threshold."""
        node = self.graph.nodes[node_id]
        if node['type'] == 'sensor_reading': #Only detect sensor reading
            if node['uncertainty'] > threshold:
                print(f"Anomaly detected: {node_id} has high uncertainty ({node['uncertainty']})")
                return True
        return False
    
    def add_stonesoup_state(self, state, inputs=None):
        """Adds a Stone Soup state estimate to the TKG."""
        timestamp = state.timestamp.timestamp() #Convert datetime to timestamp
        state_vector = state.state_vector.flatten().tolist()
        state_id = f"stonesoup_state_{timestamp}" #State Id

        # Add the state node
        self.graph.add_node(state_id, type="estimated_state", state_vector=state_vector, timestamp=timestamp)
        self.edges.append((state_id, "has_state_vector", str(state_vector), timestamp))

        #Link to inputs if they exist
        if inputs: #Inputs is a list of sensor node ids
            for input_node_id in inputs:
                self.link_sensor_readings(state_id, input_node_id, "derived_from", timestamp, confidence=1.0)

        return state_id