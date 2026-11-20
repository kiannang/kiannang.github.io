import { cn } from "@/lib/utils";

type ContainerProps = {
  children: React.ReactNode;
  className?: string;
  id?: string;
};

// A section card resting on the meadow. The meadow skips drawing grass underneath it.
export function Container({ children, className, id }: ContainerProps) {
  return (
    <section id={id} data-meadow-cover className={cn("card scroll-mt-24 px-6 py-11 sm:px-14 sm:py-16", className)}>
      {children}
    </section>
  );
}
