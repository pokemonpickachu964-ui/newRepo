using System.Windows;

namespace PoolVision.Desktop;

public partial class App : Application
{
    protected override void OnStartup(StartupEventArgs e)
    {
        // Surface unexpected errors instead of closing silently.
        DispatcherUnhandledException += (_, args) =>
        {
            MessageBox.Show(
                "An unexpected error occurred:\n\n" + args.Exception.Message +
                "\n\nSee Logs and Diagnostics for details.",
                "8 Ball Pool Vision Assistant", MessageBoxButton.OK, MessageBoxImage.Warning);
            args.Handled = true;
        };
        base.OnStartup(e);
    }
}
