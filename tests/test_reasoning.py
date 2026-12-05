import unittest

from networkx import edges, nodes

from calcmate.knowledge_graph import load_default_graph
from calcmate.knowledge_graph import load_default_graph
from calcmate.models import ExtractedProblem, Quantity
from calcmate.pipeline import CalcMatePipeline
from calcmate.wl import wl_histogram, wl_kernel
from calcmate.wl_graph import case_to_wl_graph, result_to_wl_graph
from calcmate.retrieval import load_cases_jsonl,DEFAULT_CASES_JSONL
from calcmate.wl import wl_kernel
from calcmate.wl_graph import query_to_wl_graph


class FixtureExtractor:
    def extract(self, text: str) -> ExtractedProblem:
        if "maximum height" in text:
            return ExtractedProblem(
                raw_text=text,
                target="s",
                trigger_phrases=["maximum height", "thrown upward"],
                quantities={"u": Quantity("u", 20, "m/s", "initial velocity 20 m/s")},
            )
        if "starts from rest" in text:
            return ExtractedProblem(
                raw_text=text,
                target="v",
                trigger_phrases=["starts from rest"],
                quantities={
                    "u": Quantity("u", 0, "m/s", "starts from rest"),
                    "a": Quantity("a", 2, "m/s^2", "accelerates at 2 m/s^2"),
                    "t": Quantity("t", 5, "s", "for 5 s"),
                },
            )
        return ExtractedProblem(
            raw_text=text,
            target="v",
            trigger_phrases=[],
            quantities={
                "u": Quantity("u", 10, "m/s", "initial velocity 10 m/s"),
                "a": Quantity("a", 2, "m/s^2", "accelerates at 2 m/s^2"),
                "s": Quantity("s", 50, "m", "over 50 m"),
            },
        )


class ReasoningTests(unittest.TestCase):
    def test_max_height_uses_graph_constraints_and_third_equation(self):
        pipeline = CalcMatePipeline(extractor=FixtureExtractor())
        solution = pipeline.solve(
            "A ball is thrown upward with initial velocity 20 m/s. Find the maximum height.",
            "jee",
        )

        self.assertEqual(solution.answer_symbol, "s")
        self.assertEqual(solution.answer_value, 20.4082)
        self.assertIn("constraint_max_height_v_zero", solution.applied_constraints)
        self.assertIn("constraint_free_fall_upward_a_minus_g", solution.applied_constraints)
        self.assertEqual(solution.steps[0].equation_node, "eq_v2_u2_2as")

    def test_wl_similarity_matrix(self):
        pipeline = CalcMatePipeline(extractor=FixtureExtractor())
        problems = {
                    "ball_max_height": ("A ball is thrown upward with initial velocity 20 m/s. Find the maximum height.", "jee"),
                    "car_from_rest": ("A car starts from rest and accelerates at 2 m/s^2 for 5 s. Find the final velocity.", "ncert"),
                    "train_over_50m": ("A train moving at initial velocity 10 m/s accelerates at 2 m/s^2 over 50 m. Find the final velocity.", "jee"),
                }
        hists = {}
        for name, (text, overlay) in problems.items():
            sol = pipeline.solve(text, overlay)
            hists[name] = wl_histogram(*result_to_wl_graph(sol))
    
        for a in hists:
            self.assertAlmostEqual(wl_kernel(hists[a], hists[a]), 1.0)
            for b in hists:
                if a != b:
                    self.assertLess(wl_kernel(hists[a], hists[b]), 0.5)


    def test_ncert_prefers_first_equation_when_possible(self):
        pipeline = CalcMatePipeline(extractor=FixtureExtractor())
        solution = pipeline.solve(
            "A car starts from rest and accelerates at 2 m/s^2 for 5 s. Find the final velocity.",
            "ncert",
        )

        self.assertEqual(solution.answer_symbol, "v")
        self.assertEqual(solution.answer_value, 10)
        self.assertEqual(solution.steps[0].equation_node, "eq_v_u_at")
        self.assertIn("Given:", solution.narration)

    def test_jee_overlay_keeps_concise_narration(self):
        pipeline = CalcMatePipeline(extractor=FixtureExtractor())
        solution = pipeline.solve(
            "A train moving at initial velocity 10 m/s accelerates at 2 m/s^2 over 50 m. Find the final velocity.",
            "jee",
        )

        self.assertEqual(solution.answer_symbol, "v")
        self.assertEqual(solution.steps[0].equation_node, "eq_v2_u2_2as")
        self.assertEqual(solution.narration.strip(), "v = 17.3205 m/s.")

    def test_nine_phase_trace_and_unit_validation_are_returned(self):
        pipeline = CalcMatePipeline(extractor=FixtureExtractor())
        solution = pipeline.solve(
            "A car starts from rest and accelerates at 2 m/s^2 for 5 s. Find the final velocity.",
            "ncert",
        )

        phases = [trace.phase for trace in solution.phase_trace]
        self.assertIn("1_extraction", phases)
        self.assertIn("2_hybrid_retrieval", phases)
        self.assertIn("5_sympy_solving", phases)
        self.assertIn("7_unit_validation", phases)
        self.assertIn("8_narration", phases)
        self.assertIn("9_output_and_logging", phases)
        self.assertIsNotNone(solution.unit_validation)
        self.assertTrue(solution.unit_validation.is_valid)

    def test_case_graph_vs_solution_graph(self):
        cases = {c.case_id: c for c in load_cases_jsonl(DEFAULT_CASES_JSONL)}
        pipeline = CalcMatePipeline(extractor=FixtureExtractor())
        sol = pipeline.solve(
            "A car starts from rest and accelerates at 2 m/s^2 for 5 s. Find the final velocity.",
            "ncert",
        )
        case_nodes, case_edges = case_to_wl_graph(cases["case_final_velocity_from_rest"])
        h_sol = wl_histogram(*result_to_wl_graph(sol))
        h_case = wl_histogram(case_nodes, case_edges)
        self.assertAlmostEqual(wl_kernel(h_sol, h_case), 1.0)

    def test_query_graph_retrieves_right_case(self):
        graph = load_default_graph()
        cases = {c.case_id: c for c in load_cases_jsonl(DEFAULT_CASES_JSONL)}
        texts = {
            "ball": "A ball is thrown upward with initial velocity 20 m/s. Find the maximum height.",
            "car": "A car starts from rest and accelerates at 2 m/s^2 for 5 s. Find the final velocity.",
            "train": "A train moving at initial velocity 10 m/s accelerates at 2 m/s^2 over 50 m. Find the final velocity.",
        }
        case_h = {cid: wl_histogram(*case_to_wl_graph(c, graph)) for cid, c in cases.items()}
        expected = {
            "ball": "case_max_height_upward_throw",
            "car": "case_final_velocity_from_rest",
            "train": "case_displacement_constant_acceleration",
        }
        for name, text in texts.items():
            problem = FixtureExtractor().extract(text)
            qh = wl_histogram(*query_to_wl_graph(problem, graph))
            best = max(case_h, key=lambda cid: wl_kernel(qh, case_h[cid]))
            self.assertEqual(best, expected[name])
            self.assertAlmostEqual(wl_kernel(qh, case_h[best]), 1.0)


if __name__ == "__main__":
    unittest.main()
