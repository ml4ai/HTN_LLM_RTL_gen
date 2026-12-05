# Writes eval/splits/collection.json from the placements read by hand (HRL_notes.md 4.4, Amendments 1 and 2).
# The decisions are the tables below; the script only checks them and writes them out.
import glob, json, os, re, subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
VE = os.path.expanduser("~/benchmarks/verilog-eval/dataset_spec-to-rtl")
RT = os.path.expanduser("~/benchmarks/RTLLM")

C, F = "counter", "fsm"
DATAPATH = "out: its core is a datapath"
WAVE = "out: specified by simulation waveforms; its description names no family"
LOGIC = "out: the next-state and output logic only, combinational; the state is an input"

ve_in = {
    "Prob035_count1to10": (C, "a decade counter, 1 to 10"),
    "Prob037_review2015_count1k": (C, "a counter, 0 to 999"),
    "Prob038_count15": (C, "a 4-bit binary counter"),
    "Prob040_count10": (C, "a decade counter, 0 to 9"),
    "Prob067_countslow": (C, "a decade counter with an enable"),
    "Prob068_countbcd": (C, "a 4-digit BCD counter with digit enables"),
    "Prob075_counter_2bc": (C, "a two-bit saturating counter"),
    "Prob080_timer": (C, "a loadable down-counter that flags zero"),
    "Prob088_ece241_2014_q5b": (F, "a Mealy FSM given by its transitions"),
    "Prob089_ece241_2014_q5a": (F, "a Moore FSM, a serial 2's complementer"),
    "Prob095_review2015_fsmshift": (F, "an FSM that enables a shift register for 4 cycles after reset"),
    "Prob096_review2015_fsmseq": (F, "an FSM that searches for 1101 and then holds"),
    "Prob107_fsm1s": (F, "a Moore FSM given by its diagram"),
    "Prob109_fsm1": (F, "a Moore FSM given by its diagram"),
    "Prob110_fsm2": (F, "a Moore FSM given by its diagram"),
    "Prob111_fsm2s": (F, "a Moore FSM given by its diagram"),
    "Prob119_fsm3": (F, "a Moore FSM given by its state table"),
    "Prob120_fsm3s": (F, "a Moore FSM given by its state table"),
    "Prob121_2014_q3bfsm": (F, "an FSM given by its state-assigned table"),
    "Prob127_lemmings1": (F, "an FSM: the Lemmings walker"),
    "Prob128_fsm_ps2": (F, "an FSM that finds PS/2 message boundaries"),
    "Prob129_ece241_2013_q8": (F, "a Mealy FSM that recognizes 101"),
    "Prob133_2014_q3fsm": (F, "an FSM with states A and B and a three-cycle check"),
    "Prob136_m2014_q6": (F, "an FSM given by its diagram"),
    "Prob137_fsm_serial": (F, "an FSM that recognizes serial bytes"),
    "Prob138_2012_q2fsm": (F, "an FSM given by its diagram"),
    "Prob139_2013_q2bfsm": (F, "an FSM that controls a motor"),
    "Prob140_fsm_hdlc": (F, "an FSM that decodes HDLC framing"),
    "Prob142_lemmings2": (F, "an FSM: the Lemmings walker, with falling"),
    "Prob146_fsm_serialdata": (F, "an FSM that recognizes serial bytes and outputs each byte"),
    "Prob148_2013_q2afsm": (F, "an FSM given by its diagram, an arbiter"),
    "Prob149_ece241_2013_q4": (F, "a state machine that controls a reservoir's flow"),
    "Prob151_review2015_fsm": (F, "the FSM that controls a timer"),
    "Prob152_lemmings3": (F, "an FSM: the Lemmings walker, with falling and digging"),
    "Prob154_fsm_ps2data": (F, "an FSM that finds PS/2 messages and outputs their bytes"),
    "Prob155_lemmings4": (F, "an FSM: the Lemmings walker, with a fall that can kill"),
}
ve_out = {
    "Prob031_dff": "out: a D flip-flop", "Prob034_dff8": "out: D flip-flops", "Prob041_dff8r": "out: D flip-flops",
    "Prob046_dff8p": "out: D flip-flops", "Prob047_dff8ar": "out: D flip-flops", "Prob048_m2014_q4c": "out: a D flip-flop",
    "Prob049_m2014_q4b": "out: a D flip-flop", "Prob073_dff16e": "out: D flip-flops with byte enables",
    "Prob053_m2014_q4d": "out: an XOR feeding a flip-flop", "Prob056_ece241_2013_q7": "out: a JK flip-flop",
    "Prob058_alwaysblock2": "out: an XOR written three ways", "Prob078_dualedge": "out: a dual-edge flip-flop",
    "Prob045_edgedetect2": "out: per-bit edge detection, a register", "Prob054_edgedetect": "out: per-bit edge detection, a register",
    "Prob066_edgecapture": "out: per-bit edge capture, a register",
    "Prob060_m2014_q4k": DATAPATH + " (a shift register)", "Prob061_2014_q4a": DATAPATH + " (a shift-register stage)",
    "Prob063_review2015_shiftcount": DATAPATH + " (a shift register that also counts down)",
    "Prob082_lfsr32": DATAPATH + " (an LFSR)", "Prob086_lfsr5": DATAPATH + " (an LFSR)",
    "Prob084_ece241_2013_q12": DATAPATH + " (a shift-register memory)", "Prob085_shift4": DATAPATH + " (a shift register)",
    "Prob104_mt2015_muxdff": DATAPATH + " (one stage of a register)", "Prob105_rotate100": DATAPATH + " (a rotator)",
    "Prob108_rule90": DATAPATH + " (a cellular automaton)", "Prob115_shift18": DATAPATH + " (a shift register)",
    "Prob118_history_shift": DATAPATH + " (a history shift register)", "Prob124_rule110": DATAPATH + " (a cellular automaton)",
    "Prob144_conwaylife": DATAPATH + " (a cellular automaton)", "Prob153_gshare": DATAPATH + " (a branch predictor)",
    "Prob074_ece241_2014_q4": "out: a gate-level circuit with three flip-flops; no states or transitions given",
    "Prob098_circuit7": WAVE, "Prob117_circuit9": WAVE, "Prob145_circuit8": WAVE, "Prob147_circuit10": WAVE,
    "Prob134_2014_q3c": LOGIC,
    "Prob141_count_clock": "out: excluded by the harness self-test (its reference fails); else a counter",
    "Prob156_review2015_fancytimer": "out: excluded by the harness self-test (its reference fails); else a timer of FSM, shift register and counters",
}
ve_logic = {"Prob079_fsm3onehot", "Prob091_2012_q2b", "Prob099_m2014_q6c", "Prob100_fsm3comb", "Prob135_m2014_q6b",
            "Prob143_fsm_onehot", "Prob150_review2015_fsmonehot"}

rt_in = {
    "counter_12": (C, "a counter, 0 to 11, with an enable"),
    "JC_counter": (C, "a Johnson counter, a counter by its description"),
    "up_down_counter": (C, "a 16-bit up/down counter"),
    "freq_div": (C, "a frequency divider"),
    "freq_divbyodd": (C, "a frequency divider"),
    "freq_divbyfrac": (C, "a frequency divider, by 3.5"),
    "calendar": (C, "counters for seconds, minutes and hours"),
    "signal_generator": (C, "a triangle wave: an up/down counter"),
    "fsm": (F, "a Mealy FSM that detects 10011"),
    "sequence_detector": (F, "a state machine that detects 1001"),
    "pulse_detect": (F, "detects a 0-1-0 pulse: a sequence detector"),
    "traffic_light": (F, "a traffic light: states with timed phases"),
}
rt_out = {
    "ring_counter": "out: excluded by the harness self-test (its reference fails); else a counter",
    "freq_divbyeven": "out: excluded by the harness self-test (its reference fails); else a counter",
    "square_wave": "out: excluded by the harness self-test (the stuck-at-0 stub passes); else a counter",
    "clkgenerator": "out: excluded by the harness self-test (its reference fails); no clock input",
    "asyn_fifo": "out: excluded by the harness self-test; a memory",
    "radix2_div": "out: excluded by the harness self-test; arithmetic",
    "edge_detect": "out: edge detection, a register",
    "accu": DATAPATH + " (an accumulator)", "parallel2serial": DATAPATH + " (a serializer)",
    "serial2parallel": DATAPATH + " (a deserializer)", "width_8to16": DATAPATH + " (a width converter)",
    "synchronizer": DATAPATH + " (a synchronizer)", "LFSR": DATAPATH + " (an LFSR)",
    "right_shifter": DATAPATH + " (a shift register)", "barrel_shifter": "out: combinational (a shifter)",
    "LIFObuffer": DATAPATH + " (a memory)", "RAM": DATAPATH + " (a memory)", "ROM": "out: a memory",
    "instr_reg": DATAPATH + " (a register)", "pe": DATAPATH + " (a multiply-accumulator)", "alu": "out: combinational (an ALU)",
}

SB = os.path.expanduser("~/benchmarks/CorrectRTL/ScaleBench")
BUS = "out: a memory-mapped peripheral (registers read and written by address)"
PROTO = "out: a protocol or bus interface; its core is a datapath"
sb_in = {
    "loadable_eight_bit_counter": (C, "a loadable 8-bit up-counter with an enable"),
    "clocked_output_pattern_counter": (C, "a 4-bit counter whose value sets three outputs"),
    "programmable_timebase_generator": (C, "down-counters that divide the clock by given factors"),
    "vga_sync_generator": (C, "horizontal and vertical counters for VGA timing"),
    "clock_divider_output_taps": (C, "an 8-bit clock divider"),
    "three_channel_countdown_timer": (C, "three countdown counters, each loaded by a write and flagging zero"),
    "four_bit_pattern_sequence_generator": (C, "an index counted 0 to 11 after a start pulse, with a fixed value for each"),
    "input_sequence_detector_fsm": (F, "an FSM that detects a sequence of 4-bit input values"),
    "ultrasonic_pulse_counter_fsm": (F, "an FSM with named states that controls pulse counting"),
    "ultrasonic_sensor_controller": (F, "an FSM with named states that drives an ultrasonic sensor"),
    "lcd_command_sequencer": (F, "an FSM: IDLE, READ_WAIT, FINISHED, capturing a command"),
    "lcd_command_controller": (F, "an FSM: IDLE, READ_WAIT, FINISHED, capturing a command"),
    "pushbutton_debouncer_a": (F, "an FSM with named states and debounce counters"),
    "pushbutton_debouncer_b": (F, "an FSM with named states and debounce counters"),
    "trigger_timer": (F, "an FSM: IDLE, SYNC, LEN, with duration counters"),
    "zero_length_encoding_fsm": (F, "an FSM with named states for zero-length encoding"),
    "dma_tdsp_bus_arbiter": (F, "an FSM arbiter with named grant states"),
    "avalon_memory_mapped_master": (F, "an FSM: IDLE, WAIT, DONE, for one bus transaction"),
}
sb_out = {
    "two_state_mealy_fsm": "out: described as registers and gate expressions, not states and transitions",
    "watchdog_timer": BUS, "configurable_system_timer_50k_a": BUS, "configurable_system_timer_50k_b": BUS,
    "configurable_system_timer_50m": BUS, "configurable_system_timer_d": BUS, "programmable_alarm_timer_50m": BUS,
    "interval_timer": BUS, "soc_configurable_timer": BUS, "high_resolution_timer": BUS,
    "configurable_interrupt_timer": BUS,
    "uart_transceiver_a": PROTO + " (a UART)", "uart_transceiver_b": PROTO + " (a UART)",
    "uart_transceiver_c": PROTO + " (a UART)", "uart_transceiver_d": PROTO + " (a UART)",
    "uart_transceiver_e": PROTO + " (a UART)", "i2c_command_sender": PROTO + " (an I2C serializer)",
    "eight_beat_burst_reader": PROTO, "synchronized_adjustable_clock_timer": "out: a timer with many controls and a datapath",
    "camera_register_initializer": "out: a ROM of register settings stepped through",
    "vga_sprite_game_controller": "out: a game controller with raster datapath",
    "fpga_pong_game": "out: a game with raster datapath",
    "nios_jtag_debug_control": "out: combinational by its own description",
}

used = set()
for m in ("pilot", "heldout", "nearmiss"):
    for p in json.load(open(f"{ROOT}/rtl_designs/pilot/{m}.json"))["problems"]:
        used.add((p["bench"], p["pid"]))

rows = []
for f in sorted(glob.glob(f"{VE}/*_prompt.txt")):
    pid = os.path.basename(f)[:-len("_prompt.txt")]
    clocked = bool(re.search(r"input +(logic +)?clk|\bclk\b|clock", open(f).read(), re.I))
    if pid in ve_in:
        fam, why = ve_in[pid]
    elif pid in ve_out:
        fam, why = None, ve_out[pid]
    elif pid in ve_logic:
        fam, why = None, LOGIC
    else:
        assert not clocked, pid
        fam, why = None, "out: combinational (no clock in its interface)"
    rows.append({"bench": "verilog-eval-v2", "pid": pid, "family": fam, "reason": why, "used": ("verilog-eval-v2", pid) in used})
for f in sorted(glob.glob(f"{RT}/**/design_description.txt", recursive=True)):
    pid = os.path.basename(os.path.dirname(f))
    if pid in rt_in:
        fam, why = rt_in[pid]
    elif pid in rt_out:
        fam, why = None, rt_out[pid]
    else:
        fam, why = None, "out: combinational or arithmetic"
    rows.append({"bench": "rtllm-2", "pid": pid, "family": fam, "reason": why, "used": ("rtllm-2", pid) in used})

assert len(rows) == 206, len(rows)
for c in json.load(open(f"{SB}/data/manifest.json")):
    pid = c["task_id"]
    if pid in sb_in:
        fam, why = sb_in[pid]
    elif pid in sb_out:
        fam, why = None, sb_out[pid]
    elif not c["is_sequential"]:
        fam, why = None, "out: combinational"
    else:
        fam, why = None, "out: its core is a datapath, memory, bus or processor"
    rows.append({"bench": "scalebench", "pid": pid, "family": fam, "reason": why, "used": False})
assert len(rows) == 406, len(rows)
# Amendment 2, item 1: near-identical pairs within a benchmark go to one side of the split, as one unit.
GROUPS = {"lcd_command_sequencer": "lcd_command", "lcd_command_controller": "lcd_command",
          "pushbutton_debouncer_a": "pushbutton_debouncer", "pushbutton_debouncer_b": "pushbutton_debouncer"}
for r in rows:
    if r["bench"] == "scalebench" and r["pid"] in GROUPS:
        r["group"] = GROUPS[r["pid"]]
assert set(sb_in) | set(sb_out) <= {r["pid"] for r in rows if r["bench"] == "scalebench"}
assert all(r["family"] for r in rows if r["used"]), [r["pid"] for r in rows if r["used"] and not r["family"]]
assert sum(r["used"] for r in rows) == 20
os.makedirs(f"{ROOT}/eval/splits", exist_ok=True)
out = {"protocol": "HRL_notes.md 4.4 (agreed 2026-12-04)",
       "rule": "Counters and FSMs, placed by description only. A counter: a clocked design whose state is a count stepped "
               "by a fixed rule (wrap-around, saturating, BCD, up/down, a frequency divider, a timer). An FSM: a clocked design "
               "described by its states and transitions, Moore or Mealy. Out: combinational designs, and designs whose core is "
               "a datapath. Problems the harness self-test excludes are out.",
       "final": True,
       "final_note": "Final: the researcher approved the placements on 2026-12-05 (HRL_notes.md 4.4, with Amendments 1 and 2).",
       "benchmarks": {"verilog-eval-v2": "pinned in eval/eval_config.json", "rtllm-2": "pinned in eval/eval_config.json",
                      "scalebench": "hkust-zhiyao/CorrectRTL ScaleBench/ at 83667827 (4.4, Amendment 1)"},
       "problems": rows}
json.dump(out, open(f"{ROOT}/eval/splits/collection.json", "w"), indent=1)
from collections import Counter
print(Counter((r["bench"], r["family"], r["used"]) for r in rows if r["family"]))
print(sum(1 for r in rows if r["family"]), "in")
