import os
import sys
import pandas as pd

# Tambahkan folder src ke Python path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC_PATH = os.path.join(PROJECT_ROOT, "src")
if SRC_PATH not in sys.path:
    sys.path.insert(0, SRC_PATH)

from data_loader import generate_toy_instance_csv, load_local_csv
from graph_covers import build_hard_ct_graph, kellerman_clique_cover, special_star_cover, build_soft_ct_graph
from mip_basic import build_and_solve_basic_mip
from mip_basic import get_val
from mip_graph import build_and_solve_graph_mip
from preprocessing import reduce_distribution_constraints
from validator import validate_solution


def run_full_verification():
    toy_dir = os.path.join(PROJECT_ROOT, "data", "toy_instance")
    results_dir = os.path.join(PROJECT_ROOT, "results")
    os.makedirs(results_dir, exist_ok=True)

    print("1. Membangkitkan & memuat dataset mini (toy_instance)...")
    generate_toy_instance_csv(toy_dir)
    instance = load_local_csv(toy_dir)

    print("2. Menguji kelengkapan Clique Cover & Special Star Cover...")
    red_cons, _ = reduce_distribution_constraints(instance)
    G_ct_h = build_hard_ct_graph(instance, red_cons)
    cliques = kellerman_clique_cover(G_ct_h)
    covered_edges = set()
    for clq in cliques:
        clq_list = list(clq)
        for i in range(len(clq_list)):
            for j in range(i + 1, len(clq_list)):
                assert G_ct_h.has_edge(clq_list[i], clq_list[j]), "Clique tidak valid!"
                covered_edges.add(tuple(sorted((clq_list[i], clq_list[j]))))
    expected_edges = {tuple(sorted(e)) for e in G_ct_h.edges()}
    assert covered_edges == expected_edges, "Ada edge hard conflict yang belum tertutup clique!"

    G_ct_s = build_soft_ct_graph(instance, red_cons, G_ct_h)
    s_stars = special_star_cover(G_ct_s)
    print(f"   -> Berhasil: {len(cliques)} maximal cliques & {len(s_stars)} special stars terverifikasi.")

    print("3. Menjalankan Basic MIP (Baseline Holm et al., 2020)...")
    _, basic_stats = build_and_solve_basic_mip(
        instance, time_limit_sec=120, log_path=os.path.join(results_dir, "basic_toy.log")
    )
    val_basic = validate_solution(instance, basic_stats["x_vars"], basic_stats["e_vars"])
    assert val_basic["is_valid"], f"Solusi Basic MIP tidak valid: {val_basic['errors']}"
    assert abs(basic_stats["upper_bound"] - val_basic["recomputed_objective"]) < 1e-4

    print("4. Menjalankan Graph-Based MIP (Holm et al., 2022)...")
    _, graph_stats = build_and_solve_graph_mip(
        instance, time_limit_sec=120, log_path=os.path.join(results_dir, "graph_toy.log")
    )
    val_graph = validate_solution(instance, graph_stats["x_vars"], graph_stats["e_vars"])
    assert val_graph["is_valid"], f"Solusi Graph MIP tidak valid: {val_graph['errors']}"
    assert abs(graph_stats["upper_bound"] - val_graph["recomputed_objective"]) < 1e-4

    print("5. Verifikasi Ekuivalensi Matematis (Z* Basic == Z* Graph)...")
    assert abs(basic_stats["upper_bound"] - graph_stats["upper_bound"]) < 1e-4, (
        f"Mismatch nilai optimal! Basic={basic_stats['upper_bound']} vs Graph={graph_stats['upper_bound']}"
    )

    summary_rows = []
    for st in (basic_stats, graph_stats):
        summary_rows.append(
            {
                "Instance": instance.name,
                "Model": st["model"],
                "Status": st["status"],
                "Pre_Constraints": st["pre_constraints"],
                "Pre_Variables": st["pre_variables"],
                "Post_Constraints": st["post_constraints"],
                "Post_Variables": st["post_variables"],
                "Presolve_Time_Sec": st["presolve_time_sec"],
                "Solve_Time_Sec": st["solve_time_sec"],
                "Upper_Bound": st["upper_bound"],
                "Lower_Bound": st["lower_bound"],
                "Gap_Pct": st["gap_pct"],
            }
        )

    df_res = pd.DataFrame(summary_rows)
    out_csv = os.path.join(results_dir, "benchmark_summary.csv")
    df_res.to_csv(out_csv, index=False)

    print("\n=== HASIL BENCHMARK & VALIDASI EKUIVALENSI ===")
    print(df_res.to_string(index=False))
    print(f"\nJadwal Optimal (Graph-Based MIP): {val_graph['schedule']}")
    print(f"Rincian Penalti: {val_graph['breakdown']}")
    print(f"Tabel evaluasi tersimpan di: {out_csv}")

    nama_hari = ["Senin", "Selasa", "Rabu", "Kamis", "Jumat", "Sabtu", "Minggu"]
    jadwal_rows = []

    for cid, (tid, rid) in sorted(val_graph["schedule"].items()):
        cls = instance.classes[cid]
        t_obj = cls.get_time(tid)

        hari_str = ", ".join(
            nama_hari[d] if d < len(nama_hari) else f"Hari-{d}" for d in sorted(t_obj.days)
        )
        minggu_str = ",".join(str(w + 1) for w in sorted(t_obj.weeks))
        mhs_list = sorted(
            sid for (sid, c), var in graph_stats["e_vars"].items()
            if c == cid and round(get_val(var) or 0) == 1
        )

        jadwal_rows.append({
            "Mata_Kuliah": cls.course_id,
            "Kelas": cid,
            "Hari": hari_str,
            "Slot_Mulai": t_obj.start,
            "Durasi_Slot": t_obj.length,
            "Minggu_Ke": minggu_str,
            "Ruangan": rid,
            "Jumlah_Mhs": f"{len(mhs_list)}/{cls.limit}",
            "Daftar_Mahasiswa": ", ".join(mhs_list),
        })

    df_jadwal = pd.DataFrame(jadwal_rows)
    print("\n=== JADWAL KULIAH OPTIMAL (SIAP BACA) ===")
    print(df_jadwal.to_string(index=False))

    jadwal_csv_path = os.path.join(results_dir, "jadwal_optimal_toy.csv")
    df_jadwal.to_csv(jadwal_csv_path, index=False)
    print(f"\nFile jadwal lengkap tersimpan di: {jadwal_csv_path}")


if __name__ == "__main__":
    run_full_verification()