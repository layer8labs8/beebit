// C# P/Invoke bindings for `beebit.dll` / `libbeebit.so` / `libbeebit.dylib`
// Build with: `cargo build --profile release-dll -p beebit-ffi`.
using System;
using System.Runtime.InteropServices;
using System.Text;

public static class BeeBitNative
{
    private const string LibName = "beebit";

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    public delegate int TokenCallback(IntPtr pieceUtf8, nuint pieceLen, IntPtr userData);

    [DllImport(LibName, CallingConvention = CallingConvention.Cdecl)]
    public static extern IntPtr beebit_load(
        [MarshalAs(UnmanagedType.LPUTF8Str)] string modelPath,
        int threads,
        int ctxLen,
        int gpuLayers);

    [DllImport(LibName, CallingConvention = CallingConvention.Cdecl)]
    public static extern int beebit_tokenize(
        IntPtr handle,
        [MarshalAs(UnmanagedType.LPUTF8Str)] string textUtf8,
        [Out] uint[]? outTokens,
        int outCap);

    [DllImport(LibName, CallingConvention = CallingConvention.Cdecl)]
    public static extern int beebit_generate(
        IntPtr handle,
        [MarshalAs(UnmanagedType.LPUTF8Str)] string promptUtf8,
        int maxTokens,
        float temperature,
        ulong seed,
        int applyChatTemplate,
        TokenCallback? cb,
        IntPtr userData);

    [DllImport(LibName, CallingConvention = CallingConvention.Cdecl)]
    public static extern void beebit_free(IntPtr handle);

    [DllImport(LibName, CallingConvention = CallingConvention.Cdecl)]
    private static extern IntPtr beebit_last_error();

    public static string LastError() =>
        Marshal.PtrToStringUTF8(beebit_last_error()) ?? string.Empty;

    public static void RunSample(string modelPath, string prompt)
    {
        IntPtr handle = beebit_load(modelPath, 6, 512, 0);
        if (handle == IntPtr.Zero)
            throw new InvalidOperationException($"beebit_load failed: {LastError()}");
        try
        {
            Console.Write(prompt);
            TokenCallback cb = (ptr, len, _) =>
            {
                byte[] buf = new byte[(int)len];
                Marshal.Copy(ptr, buf, 0, (int)len);
                Console.Write(Encoding.UTF8.GetString(buf));
                return 0;
            };
            int n = beebit_generate(handle, prompt, 16, 0.0f, 0, 0, cb, IntPtr.Zero);
            if (n < 0)
                throw new InvalidOperationException($"beebit_generate failed: {LastError()}");
            Console.WriteLine($"\n[generated {n} tokens]");
        }
        finally
        {
            beebit_free(handle);
        }
    }
}
