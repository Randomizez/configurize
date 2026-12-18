import asyncio
import pickle
from contextvars import copy_context

import pytest

from configurize import Config, ConfigDiff, Ref
from configurize.config import build_configdiff_from_flatten
from configurize.reference import CfgReferenceError


class Child(Config):
    size = 4
    critical_keys = ["size"]


class Root(Config):
    child = Child
    count = 2


def test_modify_unwinds_across_instances_and_restores_tracing():
    root, other = Root(), pickle.loads(pickle.dumps(Child()))
    other._tracing_set_attribute = True
    with root.modify(count=3):
        with pytest.raises(RuntimeError):
            with other.modify(size=10):
                assert (root.count, other.size) == (3, 10)
                raise RuntimeError
        assert (root.count, other.size) == (3, 4)
    assert root.count == 2
    other.size = 8
    assert [v for v, _, _ in other._all_set_history()["Child.size"]] == [8]


def test_record_relative_paths_and_replay_on_a_fresh_tree():
    root, fresh = Root(), Root()
    with root.diff() as outer:
        with root.child.diff() as inner:
            root.child.size = 6
            root.merge({"child.size": "9"})
            root.count = 3
            fresh.count = 8
            with pytest.raises(KeyError):
                root.unknown = 1
    assert inner == {"size": 9}
    assert outer == {"child.size": 9, "count": 3}
    assert root.diff(fresh).child.size == (9, 4)
    fresh.merge(outer, exists_only=True)
    assert fresh.to_dict() == root.to_dict()


def test_nested_diff_is_dynamic_but_explicit_configs_stay_strict():
    diff = build_configdiff_from_flatten({"a.b.c": (1, 2), "a.d": (3, 4)})
    assert diff._A().a.b.c == 1
    assert diff._B().a.d == 4
    with pytest.raises(KeyError):
        ConfigDiff(unknown=(1, 2))


def test_copied_context_stops_recording_only_closed_scopes():
    root = Root()
    with root.diff() as outer:
        with pytest.raises(RuntimeError):
            with root.child.diff() as inner:
                root.child.size = 5
                context = copy_context()
                raise RuntimeError
        context.run(setattr, root.child, "size", 6)
    context.run(setattr, root.child, "size", 9)
    assert outer == {"child.size": 6}
    assert inner == {"size": 5}


def test_child_task_cannot_mutate_a_finished_recording():
    async def exercise():
        root = Root()
        resume = asyncio.Event()

        async def writer():
            await resume.wait()
            root.count = 5
            with root.diff() as fresh:
                root.count = 6
            return fresh

        with root.diff() as changes:
            root.count = 3
            task = asyncio.create_task(writer())
        resume.set()
        assert await task == {"count": 6}
        assert changes == {"count": 3}

    asyncio.run(exercise())


def test_reference_and_critical_checks_keep_resolved_defaults():
    class View(Root):
        alias = Ref(".child")
        size = Ref(".child.size", 0)

        @property
        def computed(self):
            return self.child

    cfg = View()
    for name in ("alias", "computed"):
        expected = cfg.to_dict()
        cfg.assert_critical_attrs_expected(expected)
        expected[name]["size"] = 0
        with pytest.raises(Exception, match="Value different on View.child.size"):
            cfg.assert_critical_attrs_expected(expected)
    cfg.child = Child
    assert cfg.size == 4


def test_rendering_does_not_hide_later_reference_errors():
    class Broken(Config):
        missing = Ref("..source")

        @property
        def computed(self):
            return self.missing

    cfg = Broken()
    assert "computed" in repr(cfg)
    with pytest.raises(CfgReferenceError):
        _ = cfg.missing
