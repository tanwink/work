"""执行 KQA Pro 的子程序（Find / Relate / FilterConcept / What），用于求“金标答案集合”做多答案容错。"""


def neighbors_all(kg, eid, predicate, direction):
    out = set()
    for r in kg.relations_of(eid):
        if r["predicate"] == predicate and r["direction"] == direction:
            out.add(r["other"])
    return out


def exec_program(kg, program, flip_direction=False):
    env = {}
    for i, p in enumerate(program):
        fn = p.get("function")
        ins = p.get("inputs") or []
        deps = p.get("dependencies") or []
        ids = set()
        if fn == "Find":
            ids = set(kg.name2ids.get(ins[0], []))
        elif fn == "Relate":
            pred, direction = ins[0], ins[1]
            if flip_direction:
                direction = "backward" if direction == "forward" else "forward"
            for e in env.get(deps[0], set()):
                ids |= neighbors_all(kg, e, pred, direction)
        elif fn == "FilterConcept":
            cname = ins[0]
            for e in env.get(deps[0], set()):
                if cname in kg.concept_names_full(e) or cname in kg.concept_names(e):
                    ids.add(e)
        elif fn == "What":
            if deps:
                ids = set(env.get(deps[0], set()))
            elif env:
                ids = set(env[max(env)])
        elif fn == "FilterStr":
            # 简单版：按属性/关系字符串过滤（未用到时为空）
            ids = set(env.get(deps[0], set()))
        else:
            # 不支持的程序类型：返回 None 表示不可执行
            return None
        env[i] = ids
    return env.get(len(program) - 1, set())
