namespace PoolVision.Physics.Geometry;

/// <summary>
/// 2D vector used by the physics engine. Independent C# implementation of the
/// same maths as the audited Python reference (PhysicsEngine/Physics/vector2.py).
/// </summary>
public readonly struct Vec2 : IEquatable<Vec2>
{
    public readonly double X;
    public readonly double Y;

    public Vec2(double x, double y) { X = x; Y = y; }

    public static readonly Vec2 Zero = new(0.0, 0.0);
    public static readonly Vec2 UnitX = new(1.0, 0.0);
    public static readonly Vec2 UnitY = new(0.0, 1.0);

    public double LengthSq => X * X + Y * Y;
    public double Length => Math.Sqrt(LengthSq);

    public static Vec2 operator +(Vec2 a, Vec2 b) => new(a.X + b.X, a.Y + b.Y);
    public static Vec2 operator -(Vec2 a, Vec2 b) => new(a.X - b.X, a.Y - b.Y);
    public static Vec2 operator -(Vec2 a) => new(-a.X, -a.Y);
    public static Vec2 operator *(Vec2 a, double s) => new(a.X * s, a.Y * s);
    public static Vec2 operator *(double s, Vec2 a) => new(a.X * s, a.Y * s);
    public static Vec2 operator /(Vec2 a, double s) => new(a.X / s, a.Y / s);
    public static bool operator ==(Vec2 a, Vec2 b) => a.Equals(b);
    public static bool operator !=(Vec2 a, Vec2 b) => !a.Equals(b);

    public double Dot(Vec2 o) => X * o.X + Y * o.Y;
    /// <summary>Z component of the 3D cross product.</summary>
    public double Cross(Vec2 o) => X * o.Y - Y * o.X;

    public Vec2 Normalized()
    {
        double l = Length;
        return l < 1e-12 ? Zero : new Vec2(X / l, Y / l);
    }

    /// <summary>90 degrees counter-clockwise.</summary>
    public Vec2 Perpendicular() => new(-Y, X);

    public double DistanceTo(Vec2 o) => (this - o).Length;
    public double Angle => Math.Atan2(Y, X);

    public Vec2 Rotated(double rad)
    {
        double c = Math.Cos(rad), s = Math.Sin(rad);
        return new Vec2(X * c - Y * s, X * s + Y * c);
    }

    public bool Equals(Vec2 o) => X.Equals(o.X) && Y.Equals(o.Y);
    public override bool Equals(object? o) => o is Vec2 v && Equals(v);
    public override int GetHashCode() => HashCode.Combine(X, Y);
    public override string ToString() => $"({X:F4}, {Y:F4})";
}
