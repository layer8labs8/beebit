//! Zero-Dependency Pure-Rust Win32 Native Desktop GUI (`beebit.exe gui -m <model.gguf>`).
//! Exposes clean Win32 UI Automation (`EDIT` + `BUTTON`) controls for interactive use and `eyra` testing.

#[cfg(windows)]
pub mod win32_gui {
    use crate::fast_head::LmHeadStrategy;
    use crate::qwen3::{DecodeScratch, EngineMode, KvCache, Qwen3Engine};
    use crate::threadpool::SubCorePool;
    use crate::tokenizer::BpeTokenizer;
    use std::cell::UnsafeCell;
    use std::time::Instant;

    const WS_OVERLAPPEDWINDOW: u32 = 0x00CF_0000;
    const WS_VISIBLE: u32 = 0x1000_0000;
    const WS_CHILD: u32 = 0x4000_0000;
    const WS_BORDER: u32 = 0x0080_0000;
    const WS_VSCROLL: u32 = 0x0020_0000;
    const WS_TABSTOP: u32 = 0x0001_0000;
    const ES_MULTILINE: u32 = 0x0004;
    const ES_AUTOVSCROLL: u32 = 0x0040;
    const ES_AUTOHSCROLL: u32 = 0x0080;
    const ES_READONLY: u32 = 0x0800;
    const BS_DEFPUSHBUTTON: u32 = 0x0001;

    const WM_CREATE: u32 = 0x0001;
    const WM_DESTROY: u32 = 0x0002;
    const WM_SETFONT: u32 = 0x0030;
    const WM_COMMAND: u32 = 0x0111;
    const WM_APP_GENERATE: u32 = 0x8001;
    const SW_SHOW: i32 = 5;
    const COLOR_WINDOW: isize = 5;
    const DEFAULT_GUI_FONT: i32 = 17;

    const ID_EDIT_INPUT: usize = 101;
    const ID_BTN_SEND: usize = 102;
    const ID_EDIT_OUTPUT: usize = 103;

    #[repr(C)]
    struct POINT {
        x: i32,
        y: i32,
    }

    #[repr(C)]
    struct MSG {
        hwnd: isize,
        message: u32,
        w_param: usize,
        l_param: isize,
        time: u32,
        pt: POINT,
    }

    #[repr(C)]
    struct WNDCLASSEXW {
        cb_size: u32,
        style: u32,
        lpfn_wnd_proc: unsafe extern "system" fn(isize, u32, usize, isize) -> isize,
        cb_cls_extra: i32,
        cb_wnd_extra: i32,
        h_instance: isize,
        h_icon: isize,
        h_cursor: isize,
        hbr_background: isize,
        lpsz_menu_name: *const u16,
        lpsz_class_name: *const u16,
        h_icon_sm: isize,
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn GetModuleHandleW(lp_module_name: *const u16) -> isize;
    }

    #[link(name = "gdi32")]
    extern "system" {
        fn GetStockObject(i: i32) -> isize;
    }

    #[link(name = "user32")]
    extern "system" {
        fn RegisterClassExW(lpwcx: *const WNDCLASSEXW) -> u16;
        fn CreateWindowExW(
            dw_ex_style: u32,
            lp_class_name: *const u16,
            lp_window_name: *const u16,
            dw_style: u32,
            x: i32,
            y: i32,
            n_width: i32,
            n_height: i32,
            h_wnd_parent: isize,
            h_menu: isize,
            h_instance: isize,
            lp_param: *const core::ffi::c_void,
        ) -> isize;
        fn ShowWindow(h_wnd: isize, n_cmd_show: i32) -> i32;
        fn SetForegroundWindow(h_wnd: isize) -> i32;
        fn UpdateWindow(h_wnd: isize) -> i32;
        fn GetMessageW(
            lp_msg: *mut MSG,
            h_wnd: isize,
            w_msg_filter_min: u32,
            w_msg_filter_max: u32,
        ) -> i32;
        fn TranslateMessage(lp_msg: *const MSG) -> i32;
        fn DispatchMessageW(lp_msg: *const MSG) -> isize;
        fn DefWindowProcW(h_wnd: isize, msg: u32, w_param: usize, l_param: isize) -> isize;
        fn PostQuitMessage(n_exit_code: i32);
        fn GetWindowTextLengthW(h_wnd: isize) -> i32;
        fn GetWindowTextW(h_wnd: isize, lp_string: *mut u16, n_max_count: i32) -> i32;
        fn SetWindowTextW(h_wnd: isize, lp_string: *const u16) -> i32;
        fn SendMessageW(h_wnd: isize, msg: u32, w_param: usize, l_param: isize) -> isize;
        fn PostMessageW(h_wnd: isize, msg: u32, w_param: usize, l_param: isize) -> i32;
        fn SetFocus(h_wnd: isize) -> isize;
        fn LoadIconW(h_inst: isize, lp_icon_name: *const u16) -> isize;
        fn LoadImageW(
            h_inst: isize,
            name: *const u16,
            img_type: u32,
            cx: i32,
            cy: i32,
            fu_load: u32,
        ) -> isize;
    }

    struct GuiState {
        engine: Qwen3Engine,
        tokenizer: BpeTokenizer,
        pool: SubCorePool,
        kv: KvCache,
        scratch: DecodeScratch,
        mode: EngineMode,
        head_strategy: LmHeadStrategy,
        n_predict: usize,
        hwnd_input: isize,
        hwnd_btn: isize,
        hwnd_output: isize,
        transcript: String,
    }

    struct GlobalGui(UnsafeCell<Option<GuiState>>);
    unsafe impl Sync for GlobalGui {}
    static STATE: GlobalGui = GlobalGui(UnsafeCell::new(None));

    fn to_wide(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(std::iter::once(0)).collect()
    }

    unsafe fn set_text(hwnd: isize, text: &str) {
        let crlf = text.replace("\r\n", "\n").replace('\n', "\r\n");
        let w = to_wide(&crlf);
        SetWindowTextW(hwnd, w.as_ptr());
    }

    unsafe fn get_text(hwnd: isize) -> String {
        let len = GetWindowTextLengthW(hwnd);
        if len <= 0 {
            return String::new();
        }
        let mut buf = vec![0u16; (len as usize) + 1];
        let read = GetWindowTextW(hwnd, buf.as_mut_ptr(), len + 1);
        String::from_utf16_lossy(&buf[..read.max(0) as usize])
    }

    pub fn run_gui(
        engine: Qwen3Engine,
        tokenizer: BpeTokenizer,
        pool: SubCorePool,
        mode: EngineMode,
        head_strategy: LmHeadStrategy,
        mode_name: &str,
        model_label: &str,
        load_ms: f64,
        n_predict: usize,
    ) {
        let kv = engine.new_kv_cache();
        let scratch = engine.new_scratch(&pool);
        let banner = format!(
            "BeeBit Pure-Rust CPU AI Engine Ready!\nModel: {} | Arch: {} | Mode: {} | Threads: {}\nLoaded in {:.1} ms | Layer RAM: {:.1} MiB\n------------------------------------------------------------\nType a question below and click 'Send'!\n",
            model_label,
            engine.cfg.arch,
            mode_name,
            pool.num_threads(),
            load_ms,
            engine.resident_layer_bytes as f64 / (1024.0 * 1024.0)
        );

        unsafe {
            *STATE.0.get() = Some(GuiState {
                engine,
                tokenizer,
                pool,
                kv,
                scratch,
                mode,
                head_strategy,
                n_predict,
                hwnd_input: 0,
                hwnd_btn: 0,
                hwnd_output: 0,
                transcript: banner,
            });

            let h_inst = GetModuleHandleW(std::ptr::null());
            let class_name = to_wide("BeeBitPureRustWindowClass");
            let title = to_wide(&format!("BeeBit Pure-Rust AI — {model_label}"));
            let app_icon = LoadIconW(h_inst, 1 as *const u16);
            let app_icon_sm = LoadImageW(h_inst, 1 as *const u16, 1, 16, 16, 0);
            let app_icon_sm = if app_icon_sm != 0 { app_icon_sm } else { app_icon };

            let wc = WNDCLASSEXW {
                cb_size: std::mem::size_of::<WNDCLASSEXW>() as u32,
                style: 0,
                lpfn_wnd_proc: wnd_proc,
                cb_cls_extra: 0,
                cb_wnd_extra: 0,
                h_instance: h_inst,
                h_icon: app_icon,
                h_cursor: 0,
                hbr_background: COLOR_WINDOW + 1,
                lpsz_menu_name: std::ptr::null(),
                lpsz_class_name: class_name.as_ptr(),
                h_icon_sm: app_icon_sm,
            };
            RegisterClassExW(&wc);

            let hwnd = CreateWindowExW(
                0,
                class_name.as_ptr(),
                title.as_ptr(),
                WS_OVERLAPPEDWINDOW | WS_VISIBLE,
                80,
                60,
                860,
                560,
                0,
                0,
                h_inst,
                std::ptr::null(),
            );
            // Note: In Win32, the very first ShowWindow call in a process spawned with
            // STARTF_USESHOWWINDOW=SW_HIDE ignores nCmdShow and uses wShowWindow (SW_HIDE).
            // Calling ShowWindow a second time unconditionally forces SW_SHOW!
            ShowWindow(hwnd, SW_SHOW);
            ShowWindow(hwnd, SW_SHOW);
            SetForegroundWindow(hwnd);
            UpdateWindow(hwnd);

            let mut msg = MSG {
                hwnd: 0,
                message: 0,
                w_param: 0,
                l_param: 0,
                time: 0,
                pt: POINT { x: 0, y: 0 },
            };
            while GetMessageW(&mut msg, 0, 0, 0) > 0 {
                TranslateMessage(&msg);
                DispatchMessageW(&msg);
            }
        }
    }

    unsafe extern "system" fn wnd_proc(
        hwnd: isize,
        msg: u32,
        w_param: usize,
        l_param: isize,
    ) -> isize {
        match msg {
            WM_CREATE => {
                let h_inst = GetModuleHandleW(std::ptr::null());
                let font = GetStockObject(DEFAULT_GUI_FONT);
                let edit_cls = to_wide("EDIT");
                let btn_cls = to_wide("BUTTON");
                let send_txt = to_wide("Send");
                let empty = to_wide("");

                let h_out = CreateWindowExW(
                    0,
                    edit_cls.as_ptr(),
                    empty.as_ptr(),
                    WS_CHILD | WS_VISIBLE | WS_BORDER | WS_VSCROLL | ES_MULTILINE | ES_AUTOVSCROLL | ES_READONLY,
                    16,
                    16,
                    812,
                    430,
                    hwnd,
                    ID_EDIT_OUTPUT as isize,
                    h_inst,
                    std::ptr::null(),
                );
                let h_in = CreateWindowExW(
                    0,
                    edit_cls.as_ptr(),
                    empty.as_ptr(),
                    WS_CHILD | WS_VISIBLE | WS_BORDER | WS_TABSTOP | ES_AUTOHSCROLL,
                    16,
                    462,
                    690,
                    36,
                    hwnd,
                    ID_EDIT_INPUT as isize,
                    h_inst,
                    std::ptr::null(),
                );
                let h_btn = CreateWindowExW(
                    0,
                    btn_cls.as_ptr(),
                    send_txt.as_ptr(),
                    WS_CHILD | WS_VISIBLE | WS_TABSTOP | BS_DEFPUSHBUTTON,
                    718,
                    462,
                    110,
                    36,
                    hwnd,
                    ID_BTN_SEND as isize,
                    h_inst,
                    std::ptr::null(),
                );

                SendMessageW(h_out, WM_SETFONT, font as usize, 1);
                SendMessageW(h_in, WM_SETFONT, font as usize, 1);
                SendMessageW(h_btn, WM_SETFONT, font as usize, 1);

                if let Some(ref mut st) = *STATE.0.get() {
                    st.hwnd_output = h_out;
                    st.hwnd_input = h_in;
                    st.hwnd_btn = h_btn;
                    set_text(h_out, &st.transcript);
                }
                SetFocus(h_in);
                0
            }
            WM_COMMAND => {
                let id = w_param & 0xFFFF;
                let code = (w_param >> 16) & 0xFFFF;
                if id == ID_BTN_SEND && code == 0 {
                    // Post asynchronously so UIA InvokePattern returns immediately without COM deadlock
                    PostMessageW(hwnd, WM_APP_GENERATE, 0, 0);
                }
                0
            }
            WM_APP_GENERATE => {
                handle_send();
                0
            }
            WM_DESTROY => {
                PostQuitMessage(0);
                0
            }
            _ => DefWindowProcW(hwnd, msg, w_param, l_param),
        }
    }

    unsafe fn handle_send() {
        let Some(ref mut st) = *STATE.0.get() else {
            return;
        };
        let prompt = get_text(st.hwnd_input).trim().to_string();
        if prompt.is_empty() {
            return;
        }
        set_text(st.hwnd_input, "");

        st.transcript.push_str(&format!("\nUser> {}\nBeeBit> ", prompt));
        set_text(st.hwnd_output, &st.transcript);
        UpdateWindow(st.hwnd_output);

        let formatted = st
            .tokenizer
            .format_chat_messages(&st.engine.cfg.arch, &[("user".to_string(), prompt.to_string())]);
        let prompt_ids = st.tokenizer.encode(&formatted);

        let _burst = st.pool.burst_guard(!st.engine.is_full_gpu());
        let t_pp = Instant::now();
        let (mut next_tok, _) = st.engine.prefill_tokens_greedy(
            &prompt_ids,
            0,
            &mut st.kv,
            &mut st.scratch,
            &st.pool,
            st.mode,
            st.head_strategy,
        );
        let pp_secs = t_pp.elapsed().as_secs_f64();

        let mut utf8_stream = crate::tokenizer::Utf8Stream::new();
        let mut answer = String::new();
        let mut pos = prompt_ids.len();
        let mut decode_runs = 0usize;

        if !st.tokenizer.is_stop_token(next_tok) {
            answer.push_str(&utf8_stream.push_tokens(&st.tokenizer, &[next_tok]));
        }

        let t_tg = Instant::now();
        while decode_runs + 1 < st.n_predict
            && pos + 4 < st.engine.cfg.max_seq_len
            && !st.tokenizer.is_stop_token(next_tok)
        {
            let (tok, _) = st.engine.forward_token_greedy(
                next_tok,
                pos,
                &mut st.kv,
                &mut st.scratch,
                &st.pool,
                st.mode,
                st.head_strategy,
            );
            next_tok = tok;
            pos += 1;
            decode_runs += 1;
            if st.tokenizer.is_stop_token(tok) {
                break;
            }
            answer.push_str(&utf8_stream.push_tokens(&st.tokenizer, &[tok]));
        }
        answer.push_str(&utf8_stream.flush());
        drop(_burst);
        let tg_secs = t_tg.elapsed().as_secs_f64();
        let tok_s = if tg_secs > 0.0 {
            decode_runs as f64 / tg_secs
        } else {
            0.0
        };

        st.transcript.push_str(&format!(
            "{}\n[Perf: prefill {:.1} tok/s | decode {} tok @ {:.2} tok/s ({:.2} ms/tok)]\n",
            answer,
            prompt_ids.len() as f64 / pp_secs,
            decode_runs,
            tok_s,
            if decode_runs > 0 {
                (tg_secs * 1000.0) / decode_runs as f64
            } else {
                0.0
            }
        ));
        set_text(st.hwnd_output, &st.transcript);
        SetFocus(st.hwnd_input);
    }
}
