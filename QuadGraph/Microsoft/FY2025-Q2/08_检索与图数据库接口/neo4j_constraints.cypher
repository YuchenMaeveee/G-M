CREATE CONSTRAINT quadgraph_node_id IF NOT EXISTS FOR (n:Node) REQUIRE n.node_id IS UNIQUE;
CREATE INDEX quadgraph_layer IF NOT EXISTS FOR (n:Node) ON (n.layer);
CREATE INDEX quadgraph_available_time IF NOT EXISTS FOR (n:Node) ON (n.available_time);
CREATE INDEX quadgraph_status IF NOT EXISTS FOR (n:Node) ON (n.status);
