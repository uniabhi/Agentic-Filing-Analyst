# Filing analysis workflow

```mermaid
---
config:
  flowchart:
    curve: linear
---
graph TD;
	__start__([<p>__start__</p>]):::first
	prepare(prepare)
	route(route)
	clarify(clarify)
	dense(dense)
	tree(tree)
	check_evidence(check_evidence)
	generate(generate)
	alternate(alternate)
	finish(finish)
	compare(compare)
	__end__([<p>__end__</p>]):::last
	__start__ --> prepare;
	alternate -.-> dense;
	alternate -.-> tree;
	check_evidence -.-> finish;
	check_evidence -.-> generate;
	dense -.-> check_evidence;
	dense -.-> finish;
	generate -.-> alternate;
	generate -.-> finish;
	prepare -.-> clarify;
	prepare -.-> compare;
	prepare -.-> route;
	route -.-> clarify;
	route -.-> dense;
	route -.-> finish;
	route -.-> tree;
	tree -.-> check_evidence;
	tree -.-> finish;
	clarify --> __end__;
	compare --> __end__;
	finish --> __end__;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc

```
